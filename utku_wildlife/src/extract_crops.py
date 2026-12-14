"""Extract HFlip-TTA frozen embeddings on detected animal crops (and/or full strip-cropped images).

Uses features/gdino_detections.npz (from general pretrained GroundingDINO-base).
For each image:
- Crops the bottom 18px camera timestamp strip first.
- In 'crop' mode: takes the top-1 detected box (if score >= min_score), expands it by
  pad_frac (default 0.18) on each side, enforces a minimum crop size (at least 18% of
  image width/height so tiny boxes retain context), and crops tightly around the animal.
  If no box >= min_score (e.g., empty frame), falls back to a central 75% crop so the
  embedding stays consistent and empty frames remain clearly distinguishable.
- Also extracts rich tabular detection features (top-5 scores, box areas, positions,
  aspect ratios, box counts at multiple thresholds) into features/det_tabular_{train,test}.npy.

Usage:
    .venv/Scripts/python.exe src/extract_crops.py --model dinov2_l --mode crop
    .venv/Scripts/python.exe src/extract_crops.py --model bioclip2 --mode crop
    .venv/Scripts/python.exe src/extract_crops.py --model siglip_so400m --mode both
    .venv/Scripts/python.exe src/extract_crops.py --model eva02_l --mode both
    .venv/Scripts/python.exe src/extract_crops.py --model convnext_l --mode both
"""
import argparse
import gc
import time

import numpy as np
import open_clip
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from transformers import AutoImageProcessor, AutoModel

from common import FEATURES, STRIP_PX, load_split


def compute_crop_box(boxes, scores, w, h, min_score=0.12, pad_frac=0.18, min_frac=0.20):
    """Return pixel crop box (x1, y1, x2, y2) for a strip-cropped image of size (w, h)."""
    if scores[0] < min_score:
        # Fallback: central 80% crop
        dx, dy = int(0.10 * w), int(0.10 * h)
        return (dx, dy, w - dx, h - dy)

    # If top-2 box is also strong (>= 0.25 and >= 0.75 * top1), check if union is reasonable (<= 75% area)
    x1, y1, x2, y2 = boxes[0]
    if scores[1] >= 0.25 and scores[1] >= 0.75 * scores[0]:
        ux1 = min(x1, boxes[1][0])
        uy1 = min(y1, boxes[1][1])
        ux2 = max(x2, boxes[1][2])
        uy2 = max(y2, boxes[1][3])
        if (ux2 - ux1) * (uy2 - uy1) <= 0.75:
            x1, y1, x2, y2 = ux1, uy1, ux2, uy2

    bw = max(x2 - x1, min_frac)
    bh = max(y2 - y1, min_frac)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    bw_pad = bw * (1.0 + 2.0 * pad_frac)
    bh_pad = bh * (1.0 + 2.0 * pad_frac)

    nx1 = max(0.0, cx - 0.5 * bw_pad)
    ny1 = max(0.0, cy - 0.5 * bh_pad)
    nx2 = min(1.0, cx + 0.5 * bw_pad)
    ny2 = min(1.0, cy + 0.5 * bh_pad)

    px1, py1 = int(round(nx1 * w)), int(round(ny1 * h))
    px2, py2 = max(px1 + 8, int(round(nx2 * w))), max(py1 + 8, int(round(ny2 * h)))
    return (px1, py1, min(w, px2), min(h, py2))


def save_det_tabular():
    det = np.load(FEATURES / "gdino_detections.npz", allow_pickle=True)
    for split in ["train", "test"]:
        boxes = det[f"{split}_boxes"]   # (N, 5, 4)
        scores = det[f"{split}_scores"] # (N, 5)
        w = np.clip(boxes[:, :, 2] - boxes[:, :, 0], 0, 1)
        h = np.clip(boxes[:, :, 3] - boxes[:, :, 1], 0, 1)
        area = w * h
        cx = 0.5 * (boxes[:, :, 0] + boxes[:, :, 2])
        cy = 0.5 * (boxes[:, :, 1] + boxes[:, :, 3])
        aspect = w / np.maximum(h, 1e-3)

        feats = [
            scores,                                    # 5
            area[:, :3],                               # 3
            w[:, :2], h[:, :2],                        # 4
            cx[:, :2], cy[:, :2],                      # 4
            aspect[:, :2],                             # 2
            (scores >= 0.10).sum(axis=1, keepdims=True).astype(np.float32),
            (scores >= 0.20).sum(axis=1, keepdims=True).astype(np.float32),
            (scores >= 0.30).sum(axis=1, keepdims=True).astype(np.float32),
            (scores >= 0.45).sum(axis=1, keepdims=True).astype(np.float32),
            (scores[:, 0] - scores[:, 1])[:, None],    # gap
            (area[:, 0] * scores[:, 0])[:, None],      # confidence-weighted area
        ]
        X = np.concatenate(feats, axis=1).astype(np.float32)
        np.save(FEATURES / f"det_tabular_{split}.npy", X)
        print(f"Saved det_tabular_{split}.npy: {X.shape}", flush=True)


class WildlifeDS(Dataset):
    def __init__(self, paths, boxes, scores, tfm, mode="crop"):
        self.paths = paths
        self.boxes = boxes
        self.scores = scores
        self.tfm = tfm
        self.mode = mode

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        im = Image.open(self.paths[idx]).convert("RGB")
        w, h = im.size
        im = im.crop((0, 0, w, h - STRIP_PX))
        if self.mode == "crop":
            box = compute_crop_box(self.boxes[idx], self.scores[idx], w, h - STRIP_PX)
            im = im.crop(box)
        return self.tfm(im)


def load_encoder(model_key, device):
    if model_key == "dinov2_l":
        m = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, dynamic_img_size=True).to(device).eval()
        cfg = timm.data.resolve_model_data_config(m)
        tfm = T.Compose([T.Resize((392, 392), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
        def fn(x):
            f = m.forward_features(x)
            npref = getattr(m, "num_prefix_tokens", 1)
            return torch.cat([f[:, 0], f[:, npref:].mean(dim=1)], dim=-1)
        return m, tfm, fn, 16

    if model_key == "dinov2_l_reg4":
        m = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0, dynamic_img_size=True).to(device).eval()
        cfg = timm.data.resolve_model_data_config(m)
        tfm = T.Compose([T.Resize((392, 392), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
        def fn(x):
            f = m.forward_features(x)
            npref = getattr(m, "num_prefix_tokens", 5)
            return torch.cat([f[:, 0], f[:, npref:].mean(dim=1)], dim=-1)
        return m, tfm, fn, 16

    if model_key == "bioclip2":
        m, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
        m = m.to(device).eval()
        def fn(x):
            return m.encode_image(x)
        return m, preprocess, fn, 32

    if model_key == "siglip_so400m":
        for cand in ["google/siglip2-so400m-patch14-384", "google/siglip-so400m-patch14-384"]:
            try:
                proc = AutoImageProcessor.from_pretrained(cand)
                m = AutoModel.from_pretrained(cand, torch_dtype=torch.bfloat16).to(device).eval()
                print(f"Loaded {cand}", flush=True)
                break
            except Exception as e:
                print(f"Failed {cand}: {e}", flush=True)
        tfm = T.Compose([T.Resize((384, 384), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(proc.image_mean, proc.image_std)])
        def fn(x):
            out = m.get_image_features(pixel_values=x)
            return out if isinstance(out, torch.Tensor) else out.pooler_output
        return m, tfm, fn, 16

    if model_key == "eva02_l":
        m = timm.create_model("eva02_large_patch14_448.mim_m38m_ft_in22k_in1k", pretrained=True, num_classes=0).to(device).eval()
        cfg = timm.data.resolve_model_data_config(m)
        tfm = T.Compose([T.Resize((448, 448), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
        def fn(x):
            return m(x)
        return m, tfm, fn, 16

    if model_key == "convnext_l":
        m = timm.create_model("convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384", pretrained=True, num_classes=0).to(device).eval()
        cfg = timm.data.resolve_model_data_config(m)
        tfm = T.Compose([T.Resize((384, 384), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
        def fn(x):
            return m(x)
        return m, tfm, fn, 16

    raise ValueError(f"Unknown model_key: {model_key}")


@torch.no_grad()
def run_extract(model_key, mode):
    device = torch.device("cuda")
    det = np.load(FEATURES / "gdino_detections.npz", allow_pickle=True)
    train_df = load_split("train")
    test_df = load_split("test")
    assert (det["train_ids"] == train_df["id"].to_numpy()).all()
    assert (det["test_ids"] == test_df["id"].to_numpy()).all()

    modes = ["crop", "full"] if mode == "both" else [mode]
    m, tfm, fn, bs = load_encoder(model_key, device)

    for md in modes:
        tag = f"{model_key}_{md}"
        if (FEATURES / f"{tag}_train.npy").exists() and (FEATURES / f"{tag}_test.npy").exists():
            print(f"Skipping {tag} (already exists)", flush=True)
            continue
        t0 = time.time()
        print(f"\n=== Extracting {tag} (bs={bs}) ===", flush=True)
        for split, df in [("train", train_df), ("test", test_df)]:
            ds = WildlifeDS(df["path"].tolist(), det[f"{split}_boxes"], det[f"{split}_scores"], tfm, mode=md)
            dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)
            outs = []
            for x in dl:
                x = x.to(device, non_blocking=True)
                xf = torch.flip(x, dims=[-1])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    e = 0.5 * (fn(x).float() + fn(xf).float())
                outs.append(e.cpu().numpy().astype(np.float32))
            arr = np.concatenate(outs, axis=0)
            np.save(FEATURES / f"{tag}_{split}.npy", arr)
            print(f"  {tag}_{split}: {arr.shape}", flush=True)
        print(f"Done {tag} in {time.time() - t0:.1f}s", flush=True)

    del m
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", default="crop", choices=["crop", "full", "both"])
    ap.add_argument("--tabular", action="store_true")
    args = ap.parse_args()
    if args.tabular:
        save_det_tabular()
    run_extract(args.model, args.mode)
