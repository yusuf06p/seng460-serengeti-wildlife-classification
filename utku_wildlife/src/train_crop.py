"""Fine-tune a timm vision backbone on GroundingDINO animal crops (5-fold StratifiedGroupKFold).

Key anti-overfitting design for unseen camera generalization:
- Trains on tight animal crops (removing ~80% of unseen camera background).
- Random box jitter (+-10% shift/scale) during training for detector robustness.
- Strong color/grayscale/erasing + Mixup/CutMix + label smoothing.
- Explicit per-group cosine LR with warmup (backbone vs 10x head LR).
- 4-view TTA at val/test time (2 crop paddings x HFlip).

Usage:
    .venv/Scripts/python.exe src/train_crop.py --name convnextl_crop --backbone convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320 --img-size 288 --epochs 10 --lr 4e-5 --bs 16 --accum 2
"""
import argparse
import gc
import json
import math
import time

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from common import CLASSES, FEATURES, ROOT, STRIP_PX, load_split
from extract_crops import compute_crop_box


class CropDataset(Dataset):
    def __init__(self, paths, boxes, scores, labels, tfm, pad_frac=0.18, jitter=False):
        self.paths = paths
        self.boxes = boxes
        self.scores = scores
        self.labels = labels
        self.tfm = tfm
        self.pad_frac = pad_frac
        self.jitter = jitter

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        im = Image.open(self.paths[idx]).convert("RGB")
        w, h = im.size
        im = im.crop((0, 0, w, h - STRIP_PX))
        hs = h - STRIP_PX

        pad = self.pad_frac
        if self.jitter:
            pad = float(np.clip(self.pad_frac + np.random.uniform(-0.08, 0.12), 0.05, 0.38))

        x1, y1, x2, y2 = compute_crop_box(self.boxes[idx], self.scores[idx], w, hs, pad_frac=pad)
        if self.jitter:
            bw, bh = x2 - x1, y2 - y1
            dx = int(np.random.uniform(-0.08, 0.08) * bw)
            dy = int(np.random.uniform(-0.08, 0.08) * bh)
            x1 = max(0, min(w - 8, x1 + dx))
            y1 = max(0, min(hs - 8, y1 + dy))
            x2 = max(x1 + 8, min(w, x2 + dx))
            y2 = max(y1 + 8, min(hs, y2 + dy))

        im = im.crop((x1, y1, x2, y2))
        x = self.tfm(im)
        if self.labels is None:
            return x
        return x, int(self.labels[idx])


def mixup_cutmix(x, y, num_classes=6, p=0.5, mixup_alpha=0.3, cutmix_alpha=0.6):
    y_oh = F.one_hot(y, num_classes).float()
    if np.random.rand() > p:
        return x, y_oh
    bs = x.size(0)
    perm = torch.randperm(bs, device=x.device)
    if np.random.rand() < 0.5:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        return lam * x + (1 - lam) * x[perm], lam * y_oh + (1 - lam) * y_oh[perm]
    else:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        _, _, H, W = x.shape
        rw = int(W * math.sqrt(1 - lam))
        rh = int(H * math.sqrt(1 - lam))
        cx, cy = np.random.randint(W), np.random.randint(H)
        x1, x2 = max(0, cx - rw // 2), min(W, cx + rw // 2)
        y1, y2 = max(0, cy - rh // 2), min(H, cy + rh // 2)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1)) / (W * H)
        return x, lam * y_oh + (1 - lam) * y_oh[perm]


def soft_ce_loss(logits, targets, smoothing=0.1):
    n = logits.size(-1)
    targets = targets * (1.0 - smoothing) + smoothing / n
    logp = F.log_softmax(logits, dim=-1)
    return -(targets * logp).sum(dim=-1).mean()


def build_model(backbone: str, img_size: int, drop_path: float):
    kwargs = dict(pretrained=True, num_classes=len(CLASSES), drop_path_rate=drop_path)
    if any(k in backbone for k in ("dinov2", "eva02", "vit_")):
        kwargs["dynamic_img_size"] = True
    try:
        return timm.create_model(backbone, img_size=img_size, **kwargs)
    except TypeError:
        return timm.create_model(backbone, **kwargs)


def make_param_groups(model, lr, wd, head_mult=10.0):
    head_keys = ("head", "fc", "classifier")
    groups = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = any(name.startswith(k) or f".{k}." in name for k in head_keys)
        is_no_decay = (p.ndim <= 1) or name.endswith(".bias")
        groups.append({
            "params": [p],
            "base_lr": lr * (head_mult if is_head else 1.0),
            "lr": lr * (head_mult if is_head else 1.0),
            "weight_decay": 0.0 if is_no_decay else wd,
        })
    return groups


def set_lr(optimizer, step, total_steps, warmup_steps, min_lr_ratio=0.02):
    if step < warmup_steps:
        mult = (step + 1) / max(1, warmup_steps)
    else:
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        mult = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
    for g in optimizer.param_groups:
        g["lr"] = g["base_lr"] * mult


@torch.no_grad()
def predict_tta(model, paths, boxes, scores, val_tfm, bs, device, pads=(0.16, 0.28)):
    model.eval()
    probs_sum = None
    for pad in pads:
        ds = CropDataset(paths, boxes, scores, None, val_tfm, pad_frac=pad, jitter=False)
        dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)
        preds = []
        for x in dl:
            x = x.to(device, non_blocking=True)
            xf = torch.flip(x, dims=[-1])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p1 = F.softmax(model(x).float(), dim=-1)
                p2 = F.softmax(model(xf).float(), dim=-1)
                p = 0.5 * (p1 + p2)
            preds.append(p.cpu().numpy())
        p_pad = np.concatenate(preds, axis=0)
        probs_sum = p_pad if probs_sum is None else probs_sum + p_pad
    return (probs_sum / len(pads)).astype(np.float32)


def train_fold(fold, tr_idx, va_idx, train_df, test_df, det, args):
    device = torch.device("cuda")
    t0 = time.time()
    print(f"\n=== {args.name} | fold {fold} (tr={len(tr_idx)}, va={len(va_idx)}) ===", flush=True)

    model = build_model(args.backbone, args.img_size, args.drop_path).to(device)
    if hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg["mean"], cfg["std"]

    tr_tfm = T.Compose([
        T.RandomResizedCrop(args.img_size, scale=(0.72, 1.0), ratio=(0.8, 1.25), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(0.5),
        T.ColorJitter(0.25, 0.25, 0.25, 0.06),
        T.RandomGrayscale(0.10),
        T.ToTensor(),
        T.Normalize(mean, std),
        T.RandomErasing(p=0.25, scale=(0.02, 0.18)),
    ])
    va_tfm = T.Compose([
        T.Resize((args.img_size, args.img_size), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    tr_paths = train_df["path"].iloc[tr_idx].tolist()
    va_paths = train_df["path"].iloc[va_idx].tolist()
    te_paths = test_df["path"].tolist()
    tr_y = train_df["y"].to_numpy()[tr_idx]
    va_y = train_df["y"].to_numpy()[va_idx]

    tr_ds = CropDataset(tr_paths, det["train_boxes"][tr_idx], det["train_scores"][tr_idx], tr_y, tr_tfm, pad_frac=0.18, jitter=True)
    tr_dl = DataLoader(tr_ds, batch_size=args.bs, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

    opt = torch.optim.AdamW(make_param_groups(model, args.lr, args.wd, head_mult=10.0))
    steps_per_epoch = max(1, len(tr_dl) // args.accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(0.1 * total_steps)

    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / f"{args.name}_fold{fold}.pt"

    best_f1 = -1.0
    best_val_probs = None
    global_step = 0
    history = []

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for step, (x, y) in enumerate(tr_dl):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x, y_soft = mixup_cutmix(x, y, num_classes=len(CLASSES), p=0.5)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = soft_ce_loss(logits, y_soft, smoothing=0.1) / args.accum
            loss.backward()
            loss_sum += loss.item() * args.accum

            if (step + 1) % args.accum == 0 or (step + 1) == len(tr_dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                set_lr(opt, global_step, total_steps, warmup_steps)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

        # Quick 2-view val check each epoch
        va_probs = predict_tta(model, va_paths, det["train_boxes"][va_idx], det["train_scores"][va_idx], va_tfm, args.bs, device, pads=(0.18,))
        va_f1 = f1_score(va_y, va_probs.argmax(1), average="macro")
        history.append({"epoch": ep, "loss": round(loss_sum / len(tr_dl), 4), "val_f1": round(float(va_f1), 5)})
        print(f"  ep {ep:02d}/{args.epochs}  loss={loss_sum/len(tr_dl):.4f}  val_f1={va_f1:.5f}  ({time.time()-ep_t0:.1f}s)", flush=True)

        if va_f1 > best_f1:
            best_f1 = va_f1
            torch.save(model.state_dict(), ckpt_path)

    # Load best checkpoint and run 4-view TTA on val & test
    del opt
    gc.collect()
    torch.cuda.empty_cache()
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    best_val_probs = predict_tta(model, va_paths, det["train_boxes"][va_idx], det["train_scores"][va_idx], va_tfm, args.bs, device, pads=(0.14, 0.28))
    tta_f1 = f1_score(va_y, best_val_probs.argmax(1), average="macro")
    te_probs = predict_tta(model, te_paths, det["test_boxes"], det["test_scores"], va_tfm, args.bs, device, pads=(0.14, 0.28))

    np.save(FEATURES / f"ft_{args.name}_fold{fold}_val.npy", best_val_probs)
    np.save(FEATURES / f"ft_{args.name}_fold{fold}_validx.npy", va_idx)
    np.save(FEATURES / f"ft_{args.name}_fold{fold}_test.npy", te_probs)
    with open(ckpt_dir / f"{args.name}_fold{fold}.json", "w") as f:
        json.dump({"best_f1": best_f1, "tta_f1": float(tta_f1), "history": history}, f, indent=2)

    print(f"Finished fold {fold}: best_f1={best_f1:.5f}, 4-view TTA val_f1={tta_f1:.5f} ({time.time()-t0:.1f}s)", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return va_idx, best_val_probs, te_probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--img-size", type=int, default=288)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--drop-path", type=float, default=0.2)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    train_df = load_split("train")
    test_df = load_split("test")
    det = np.load(FEATURES / "gdino_detections.npz", allow_pickle=True)
    groups = np.load(FEATURES / "groups_train.npy")
    y = train_df["y"].to_numpy()

    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    splits = list(splitter.split(train_df, y, groups))

    oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    done_mask = np.zeros(len(y), dtype=bool)
    for k in args.folds:
        val_file = FEATURES / f"ft_{args.name}_fold{k}_val.npy"
        if val_file.exists():
            va_idx = np.load(FEATURES / f"ft_{args.name}_fold{k}_validx.npy")
            va_p = np.load(val_file)
            print(f"Skipping fold {k} (already exists, f1={f1_score(y[va_idx], va_p.argmax(1), average='macro'):.5f})", flush=True)
        else:
            tr_idx, va_idx = splits[k]
            va_idx, va_p, _ = train_fold(k, tr_idx, va_idx, train_df, test_df, det, args)
        oof[va_idx] = va_p
        done_mask[va_idx] = True

    if done_mask.all():
        print(f"\n=== {args.name} FULL 5-FOLD OOF MACRO F1 = {f1_score(y, oof.argmax(1), average='macro'):.5f} ===", flush=True)


if __name__ == "__main__":
    main()
