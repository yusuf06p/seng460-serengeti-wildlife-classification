"""Fine-tune a timm backbone end to end, one CV fold at a time.

- The camera info strip at the bottom of every frame (brand, date) is cropped away so
  the model cannot use it as a camera shortcut.
- Folds are StratifiedGroupKFold over the approximate camera groups (groups.py), so
  validation images come from backgrounds not seen in training.
- Saves the best-F1 checkpoint, out-of-fold probabilities and test probabilities
  (h-flip TTA) to features/ for ensembling.

Usage:
    uv run python src/train.py --fold 0
    uv run python src/train.py --fold all          # 5 folds sequentially
    uv run python src/train.py --fold 0 --model convnext_small.fb_in22k_ft_in1k_384 --size 320 448
"""
import argparse
import json
import math
import time

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from timm.optim import create_optimizer_v2
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm

from common import CLASSES, FEATURES, ROOT, STRIP_PX, load_split

N_FOLDS = 5


class ImageDS(Dataset):
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = paths, labels, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        w, h = im.size
        im = im.crop((0, 0, w, h - STRIP_PX))
        return self.tf(im), self.labels[i]


def transforms(size, mean, std):
    h, w = size
    train = T.Compose([
        T.RandomResizedCrop((h, w), scale=(0.5, 1.0), ratio=(1.1, 1.8),
                            interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.3, 0.3, 0.2, 0.03)], p=0.8),
        T.RandomGrayscale(p=0.15),  # night IR frames are grayscale
        T.ToTensor(),
        T.Normalize(mean, std),
        T.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])
    evaluate = T.Compose([
        T.Resize((h, w), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return train, evaluate


def make_folds(y, groups):
    sgkf = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=0)
    return list(sgkf.split(np.zeros(len(y)), y, groups))


@torch.no_grad()
def predict(model, loader, tta=True):
    model.eval()
    out = []
    for x, _ in loader:
        x = x.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x).float()
            if tta:
                logits = (logits + model(torch.flip(x, dims=[3])).float()) / 2
        out.append(logits.softmax(1).cpu().numpy())
    return np.concatenate(out)


def run_fold(args, fold, train_df, test_df, folds):
    torch.manual_seed(fold)
    tr_idx, va_idx = folds[fold]
    model = timm.create_model(args.model, pretrained=True, num_classes=len(CLASSES),
                              drop_path_rate=args.drop_path,
                              **({"dynamic_img_size": True} if "vit" in args.model else {}))
    if args.grad_ckpt:
        model.set_grad_checkpointing(True)
    model = model.cuda()
    cfg = model.pretrained_cfg
    tf_train, tf_eval = transforms(args.size, cfg["mean"], cfg["std"])

    paths, labels = train_df["path"].to_numpy(), train_df["y"].to_numpy()
    # Windows spawns a full Python process per worker; keep the total small to avoid
    # exhausting the page file (error 1455). Only the train loader keeps its workers.
    dl_tr = DataLoader(ImageDS(paths[tr_idx], labels[tr_idx], tf_train), batch_size=args.batch_size,
                       shuffle=True, drop_last=True, num_workers=args.workers, pin_memory=True,
                       persistent_workers=args.workers > 0)
    ev = dict(batch_size=args.batch_size * 2, num_workers=min(2, args.workers), pin_memory=True)
    dl_va = DataLoader(ImageDS(paths[va_idx], labels[va_idx], tf_eval), **ev)
    dl_te = DataLoader(ImageDS(test_df["path"].to_numpy(), np.zeros(len(test_df), int), tf_eval), **ev)

    opt = create_optimizer_v2(model, "adamw", lr=args.lr, weight_decay=args.wd,
                              layer_decay=args.layer_decay)
    # timm stores layer decay as "lr_scale" and only its own schedulers apply it; bake
    # it into each group's lr so LambdaLR scales the right base. The freshly initialised
    # classifier gets an extra multiplier so it catches up with the pretrained body.
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    for g in opt.param_groups:
        scale = g.pop("lr_scale", 1.0)
        if any(id(p) in head_ids for p in g["params"]):
            scale *= args.head_lr_mult
        g["lr"] = args.lr * scale
    steps_per_epoch = len(dl_tr) // args.accum
    total = args.epochs * steps_per_epoch
    warmup = max(1, min(steps_per_epoch, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total - warmup)))))
    mixup = Mixup(mixup_alpha=0.2, cutmix_alpha=1.0, prob=args.mix_prob, label_smoothing=0.1,
                  num_classes=len(CLASSES))
    crit = SoftTargetCrossEntropy()

    tag = f"{args.name}_fold{fold}"
    ckpt = ROOT / "checkpoints" / f"{tag}.pt"
    ckpt.parent.mkdir(exist_ok=True)
    best_f1, best_probs, history = -1.0, None, []
    for epoch in range(args.epochs):
        model.train()
        t0, running = time.time(), 0.0
        opt.zero_grad(set_to_none=True)
        for step, (x, y) in enumerate(tqdm(dl_tr, desc=f"{tag} ep{epoch}", leave=False)):
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            x, y_soft = mixup(x, y)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = crit(model(x), y_soft) / args.accum
            loss.backward()
            if (step + 1) % args.accum == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
            running += loss.item() * args.accum
        probs = predict(model, dl_va, tta=False)
        f1 = f1_score(labels[va_idx], probs.argmax(1), average="macro")
        history.append({"epoch": epoch, "loss": running / len(dl_tr), "val_f1": f1})
        print(f"{tag} ep{epoch:02d} loss {running / len(dl_tr):.4f} val macroF1 {f1:.4f} "
              f"({time.time() - t0:.0f}s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), ckpt)

    model.load_state_dict(torch.load(ckpt, map_location="cuda"))
    va_probs = predict(model, dl_va, tta=True)
    te_probs = predict(model, dl_te, tta=True)
    f1_tta = f1_score(labels[va_idx], va_probs.argmax(1), average="macro")
    print(f"{tag} best val macroF1 {best_f1:.4f}, with flip TTA {f1_tta:.4f}", flush=True)
    np.save(FEATURES / f"ft_{tag}_val.npy", va_probs)
    np.save(FEATURES / f"ft_{tag}_validx.npy", va_idx)
    np.save(FEATURES / f"ft_{tag}_test.npy", te_probs)
    (ROOT / "checkpoints" / f"{tag}.json").write_text(json.dumps(
        {"args": vars(args), "best_f1": best_f1, "f1_tta": f1_tta, "history": history}, indent=2))
    return f1_tta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m")
    ap.add_argument("--name", default=None, help="run name (defaults to model name)")
    ap.add_argument("--fold", default="0", help="fold index or 'all'")
    ap.add_argument("--size", type=int, nargs=2, default=[322, 448], metavar=("H", "W"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head-lr-mult", type=float, default=10.0)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--layer-decay", type=float, default=0.75)
    ap.add_argument("--drop-path", type=float, default=0.1)
    ap.add_argument("--mix-prob", type=float, default=0.5)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-steps", type=int, default=0, help="debug: truncate the train set")
    args = ap.parse_args()
    args.name = args.name or args.model.split(".")[0]

    train_df, test_df = load_split("train"), load_split("test")
    folds = make_folds(train_df["y"].to_numpy(), np.load(FEATURES / "groups_train.npy"))
    if args.limit_steps:
        n = args.limit_steps * args.batch_size
        folds = [(tr[:n], va[: n // 2]) for tr, va in folds]
        test_df = test_df.iloc[: n // 2]
    fold_ids = range(N_FOLDS) if args.fold == "all" else [int(args.fold)]
    scores = [run_fold(args, f, train_df, test_df, folds) for f in fold_ids]
    print("fold F1:", np.round(scores, 4).tolist(), "mean", round(float(np.mean(scores)), 4))


if __name__ == "__main__":
    main()
