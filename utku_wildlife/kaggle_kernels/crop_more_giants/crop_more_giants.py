"""Extract 4-view multi-padding HFlip-TTA embeddings on GroundingDINO animal crops from 4 more diverse SOTA models.

Models (all public pretrained weights, zero Snapshot Serengeti data):
1. SigLIP-v1 SO400M-384 (vit_so400m_patch14_siglip_384)
2. EVA-02-Large-448 4-view (eva02_large_patch14_448.mim_m38m_ft_in22k_in1k)
3. OpenAI CLIP ViT-L/14-336 on crops (vit_large_patch14_clip_336.openai)
4. CAFormer-B36-384 (caformer_b36.sail_in22k_ft_in1k_384 — Conv+Attention hybrid)
"""
import gc
import time
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

STRIP_PX = 18
OUT_DIR = Path("/kaggle/working")


def find_comp_root() -> Path:
    inp = Path("/kaggle/input")
    for cand in [inp / "competitions" / "seng-460", inp / "seng-460"]:
        if cand.is_dir():
            return cand
    raise FileNotFoundError("Could not find seng-460 competition dir")


def find_det_file() -> Path:
    found = list(Path("/kaggle/input").rglob("gdino_detections.npz"))
    assert found
    return found[0]


def resolve_img_dir(comp: Path, split: str) -> Path:
    d2 = comp / split / split
    return d2 if (d2.is_dir() and any(d2.glob("*.jpg"))) else comp / split


def compute_crop_box(boxes, scores, w, h, min_score=0.12, pad_frac=0.18, min_frac=0.20):
    if scores[0] < min_score:
        dx, dy = int(0.10 * w), int(0.10 * h)
        return (dx, dy, w - dx, h - dy)
    x1, y1, x2, y2 = boxes[0]
    if scores[1] >= 0.25 and scores[1] >= 0.75 * scores[0]:
        ux1, uy1 = min(x1, boxes[1][0]), min(y1, boxes[1][1])
        ux2, uy2 = max(x2, boxes[1][2]), max(y2, boxes[1][3])
        if (ux2 - ux1) * (uy2 - uy1) <= 0.75:
            x1, y1, x2, y2 = ux1, uy1, ux2, uy2
    bw = max(x2 - x1, min_frac)
    bh = max(y2 - y1, min_frac)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw_pad, bh_pad = bw * (1.0 + 2.0 * pad_frac), bh * (1.0 + 2.0 * pad_frac)
    nx1, ny1 = max(0.0, cx - 0.5 * bw_pad), max(0.0, cy - 0.5 * bh_pad)
    nx2, ny2 = min(1.0, cx + 0.5 * bw_pad), min(1.0, cy + 0.5 * bh_pad)
    px1, py1 = int(round(nx1 * w)), int(round(ny1 * h))
    px2, py2 = max(px1 + 8, int(round(nx2 * w))), max(py1 + 8, int(round(ny2 * h)))
    return (px1, py1, min(w, px2), min(h, py2))


class CropDS(Dataset):
    def __init__(self, ids, img_dir, boxes, scores, tfm, pad_frac):
        self.ids = ids
        self.img_dir = img_dir
        self.boxes = boxes
        self.scores = scores
        self.tfm = tfm
        self.pad_frac = pad_frac

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        im = Image.open(self.img_dir / f"{self.ids[idx]}.jpg").convert("RGB")
        w, h = im.size
        im = im.crop((0, 0, w, h - STRIP_PX))
        box = compute_crop_box(self.boxes[idx], self.scores[idx], w, h - STRIP_PX, pad_frac=self.pad_frac)
        return self.tfm(im.crop(box))


@torch.no_grad()
def extract_model(tag, model_id, img_size, train_ids, train_dir, tr_boxes, tr_scores,
                  test_ids, test_dir, te_boxes, te_scores, bs=16, pads=(0.12, 0.28)):
    t0 = time.time()
    print(f"\n=== Extracting {tag} ({model_id}, size={img_size}) ===", flush=True)
    device = torch.device("cuda")
    model = timm.create_model(model_id, pretrained=True, num_classes=0).to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)
    tfm = T.Compose([
        T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(cfg["mean"], cfg["std"]),
    ])

    def run_split(ids, img_dir, boxes, scores):
        acc = None
        for pad in pads:
            ds = CropDS(ids, img_dir, boxes, scores, tfm, pad_frac=pad)
            dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
            outs = []
            for x in dl:
                x = x.to(device, non_blocking=True)
                xf = torch.flip(x, dims=[-1])
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    e = 0.5 * (model(x).float() + model(xf).float())
                outs.append(e.cpu().numpy().astype(np.float32))
            arr = np.concatenate(outs, axis=0)
            acc = arr if acc is None else acc + arr
        return (acc / len(pads)).astype(np.float32)

    tr = run_split(train_ids, train_dir, tr_boxes, tr_scores)
    te = run_split(test_ids, test_dir, te_boxes, te_scores)
    np.save(OUT_DIR / f"{tag}_train.npy", tr)
    np.save(OUT_DIR / f"{tag}_test.npy", te)
    print(f"Saved {tag}: train={tr.shape}, test={te.shape} in {time.time()-t0:.1f}s", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    comp = find_comp_root()
    det = np.load(find_det_file(), allow_pickle=True)
    train_ids = det["train_ids"].tolist()
    test_ids = det["test_ids"].tolist()
    train_dir = resolve_img_dir(comp, "train")
    test_dir = resolve_img_dir(comp, "test")

    specs = [
        ("siglip1_so400m_crop", "vit_so400m_patch14_siglip_384", 384, 16),
        ("eva02_l_448_4v_crop", "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k", 448, 16),
        ("clip_l336_crop", "vit_large_patch14_clip_336.openai", 336, 32),
        ("caformer_b36_crop", "caformer_b36.sail_in22k_ft_in1k_384", 384, 32),
    ]
    for tag, mid, sz, bs in specs:
        try:
            extract_model(
                tag, mid, sz,
                train_ids, train_dir, det["train_boxes"], det["train_scores"],
                test_ids, test_dir, det["test_boxes"], det["test_scores"],
                bs=bs,
            )
        except Exception as e:
            print(f"Skipped {tag} due to error: {e}", flush=True)

    print("\nALL DONE!", sorted(p.name for p in OUT_DIR.glob("*.npy")))


if __name__ == "__main__":
    main()
