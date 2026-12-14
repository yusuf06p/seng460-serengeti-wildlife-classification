"""Extract multi-padding HFlip-TTA embeddings on GroundingDINO animal crops from giant SOTA models.

Models (all public pretrained weights, zero Snapshot Serengeti data):
1. DINOv2-Giant-Reg4 (vit_giant_patch14_reg4_dinov2.lvd142m, 392x392, 4-view: 2 pads x HFlip)
2. DINOv2-Large-Reg4 (vit_large_patch14_reg4_dinov2.lvd142m, 448x448, 4-view: 2 pads x HFlip)
3. Swin-Large-384 (swin_large_patch4_window12_384.ms_in22k_ft_in1k, 4-view: 2 pads x HFlip)
4. ConvNeXt-XXLarge (convnext_xxlarge.clip_laion2b_soup_ft_in1k, 256x256, 4-view: 2 pads x HFlip)
"""
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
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
    inp = Path("/kaggle/input")
    found = list(inp.rglob("gdino_detections.npz"))
    assert found, f"Could not find gdino_detections.npz under {inp}"
    return found[0]


def resolve_img_dir(comp: Path, split: str) -> Path:
    d2 = comp / split / split
    if d2.is_dir() and any(d2.glob("*.jpg")):
        return d2
    return comp / split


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
                  test_ids, test_dir, te_boxes, te_scores, bs=16, cls_and_mean=False, pads=(0.14, 0.28)):
    t0 = time.time()
    print(f"\n=== Extracting {tag} ({model_id}, size={img_size}, pads={pads}) ===", flush=True)
    device = torch.device("cuda")
    kwargs = dict(pretrained=True, num_classes=0)
    if "dinov2" in model_id:
        kwargs["dynamic_img_size"] = True
    model = timm.create_model(model_id, **kwargs).to(device).eval()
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
                    if cls_and_mean:
                        f1 = model.forward_features(x)
                        f2 = model.forward_features(xf)
                        npref = getattr(model, "num_prefix_tokens", 5)
                        e1 = torch.cat([f1[:, 0], f1[:, npref:].mean(dim=1)], dim=-1)
                        e2 = torch.cat([f2[:, 0], f2[:, npref:].mean(dim=1)], dim=-1)
                    else:
                        e1 = model(x)
                        e2 = model(xf)
                    e = 0.5 * (e1.float() + e2.float())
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

    np.save(OUT_DIR / "train_ids.npy", det["train_ids"])
    np.save(OUT_DIR / "test_ids.npy", det["test_ids"])

    # 1. DINOv2-Giant-Reg4 on crops (4-view TTA)
    extract_model(
        "dinov2_g_reg4_crop",
        "vit_giant_patch14_reg4_dinov2.lvd142m",
        392,
        train_ids, train_dir, det["train_boxes"], det["train_scores"],
        test_ids, test_dir, det["test_boxes"], det["test_scores"],
        bs=16, cls_and_mean=True,
    )

    # 2. DINOv2-Large-Reg4 high-res 448 on crops (4-view TTA)
    extract_model(
        "dinov2_l_reg4_448_crop",
        "vit_large_patch14_reg4_dinov2.lvd142m",
        448,
        train_ids, train_dir, det["train_boxes"], det["train_scores"],
        test_ids, test_dir, det["test_boxes"], det["test_scores"],
        bs=16, cls_and_mean=True,
    )

    # 3. Swin-Large-384 on crops (4-view TTA)
    extract_model(
        "swin_l_384_crop",
        "swin_large_patch4_window12_384.ms_in22k_ft_in1k",
        384,
        train_ids, train_dir, det["train_boxes"], det["train_scores"],
        test_ids, test_dir, det["test_boxes"], det["test_scores"],
        bs=32, cls_and_mean=False,
    )

    # 4. ConvNeXt-XXLarge on crops (4-view TTA)
    try:
        extract_model(
            "convnext_xxl_crop",
            "convnext_xxlarge.clip_laion2b_soup_ft_in1k",
            256,
            train_ids, train_dir, det["train_boxes"], det["train_scores"],
            test_ids, test_dir, det["test_boxes"], det["test_scores"],
            bs=16, cls_and_mean=False,
        )
    except Exception as e:
        print(f"ConvNeXt-XXL skipped due to error: {e}", flush=True)

    print("\nALL DONE!", sorted(p.name for p in OUT_DIR.glob("*.npy")))


if __name__ == "__main__":
    main()
