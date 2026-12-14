"""Evaluate all 5 animal-crop backbones individually and combined (LogReg + MLP)."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CLASSES, FEATURES, SUBMISSIONS, load_split


def load_block(name, split):
    arr = np.load(FEATURES / f"{name}_{split}.npy").astype(np.float32)
    if name == "det_tabular":
        return arr
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)


def eval_lr(names, Cs, y, groups, test_ids, tag=None):
    X = np.concatenate([load_block(n, "train") for n in names], axis=1)
    Xt = np.concatenate([load_block(n, "test") for n in names], axis=1)
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=0)

    best = None
    for C in Cs:
        oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
        for tr, va in splitter.split(X, y, groups):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X[tr], y[tr])
            oof[va] = m.predict_proba(X[va])
        sc = f1_score(y, oof.argmax(1), average="macro")
        if best is None or sc > best[0]:
            best = (sc, C, oof)

    sc, C, oof = best
    print(f"[LR  {(tag or '+'.join(names)):40s}] dim={X.shape[1]:5d} C={C:<6} OOF F1={sc:.5f}", flush=True)
    if tag:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X, y)
        pt = m.predict_proba(Xt)
        np.save(FEATURES / f"oof_{tag}.npy", oof)
        np.save(FEATURES / f"testprob_{tag}.npy", pt)
        sub = pd.DataFrame({"id": test_ids, "label": [CLASSES[i] for i in pt.argmax(1)]})
        sub.to_csv(SUBMISSIONS / f"{tag}.csv", index=False)
        print(f"  -> wrote submissions/{tag}.csv  counts={sub['label'].value_counts().to_dict()}", flush=True)
    return sc, oof


def eval_mlp(names, y, groups, test_ids, tag, seeds=(0, 1, 2)):
    """Regularized residual MLP probe with cosine LR, dropout, weight decay, label smoothing."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = np.concatenate([load_block(n, "train") for n in names], axis=1)
    Xt = np.concatenate([load_block(n, "test") for n in names], axis=1)
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=0)

    oof_total = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    test_total = np.zeros((len(Xt), len(CLASSES)), dtype=np.float32)

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
        test_preds = np.zeros((len(Xt), len(CLASSES)), dtype=np.float32)

        for tr, va in splitter.split(X, y, groups):
            scaler = StandardScaler().fit(X[tr])
            Xtr = torch.tensor(scaler.transform(X[tr]), dtype=torch.float32, device=device)
            ytr = torch.tensor(y[tr], dtype=torch.long, device=device)
            Xva = torch.tensor(scaler.transform(X[va]), dtype=torch.float32, device=device)
            Xte = torch.tensor(scaler.transform(Xt), dtype=torch.float32, device=device)

            net = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(X.shape[1], 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.4),
                nn.Linear(512, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(128, len(CLASSES)),
            ).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)

            best_va_f1 = -1.0
            best_va_p = None
            best_te_p = None
            bs = 128
            for ep in range(35):
                net.train()
                perm = torch.randperm(len(Xtr), device=device)
                for i in range(0, len(Xtr), bs):
                    idx = perm[i:i + bs]
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(net(Xtr[idx]), ytr[idx], label_smoothing=0.08)
                    loss.backward()
                    opt.step()
                sched.step()
                net.eval()
                with torch.no_grad():
                    vp = F.softmax(net(Xva), dim=-1).cpu().numpy()
                vf1 = f1_score(y[va], vp.argmax(1), average="macro")
                if vf1 > best_va_f1:
                    best_va_f1 = vf1
                    best_va_p = vp
                    with torch.no_grad():
                        best_te_p = F.softmax(net(Xte), dim=-1).cpu().numpy()
            oof[va] = best_va_p
            test_preds += best_te_p / 5.0

        oof_total += oof / len(seeds)
        test_total += test_preds / len(seeds)

    sc = f1_score(y, oof_total.argmax(1), average="macro")
    print(f"[MLP {tag:40s}] dim={X.shape[1]:5d} seeds={len(seeds)} OOF F1={sc:.5f}", flush=True)
    np.save(FEATURES / f"oof_{tag}.npy", oof_total)
    np.save(FEATURES / f"testprob_{tag}.npy", test_total)
    sub = pd.DataFrame({"id": test_ids, "label": [CLASSES[i] for i in test_total.argmax(1)]})
    sub.to_csv(SUBMISSIONS / f"{tag}.csv", index=False)
    print(f"  -> wrote submissions/{tag}.csv  counts={sub['label'].value_counts().to_dict()}", flush=True)
    return sc, oof_total


def main():
    train = load_split("train")
    test = load_split("test")
    y = train["y"].to_numpy()
    groups = np.load(FEATURES / "groups_train.npy")
    test_ids = test["id"]

    # Individual new crop backbones
    for name in ["siglip_so400m_crop", "eva02_l_crop", "convnext_l_crop"]:
        eval_lr([name], [0.002, 0.005, 0.01], y, groups, test_ids)

    # Pure-crop 5-backbone ensemble (ZERO full-image background!)
    crop_feats = ["dinov2_l_crop", "siglip_so400m_crop", "eva02_l_crop", "convnext_l_crop", "bioclip2_crop", "det_tabular"]
    sc_lr, oof_lr = eval_lr(crop_feats, [0.0005, 0.001, 0.002, 0.005], y, groups, test_ids, tag="probe_crop5_lr")
    sc_mlp, oof_mlp = eval_mlp(crop_feats, y, groups, test_ids, tag="probe_crop5_mlp")

    # Blend LR + MLP on pure crops
    p_lr = np.load(FEATURES / "testprob_probe_crop5_lr.npy")
    p_mlp = np.load(FEATURES / "testprob_probe_crop5_mlp.npy")
    blend_oof = 0.5 * oof_lr + 0.5 * oof_mlp
    blend_te = 0.5 * p_lr + 0.5 * p_mlp
    print(f"\n[BLEND Pure-Crop5 LR+MLP] OOF F1 = {f1_score(y, blend_oof.argmax(1), average='macro'):.5f}")
    print(classification_report(y, blend_oof.argmax(1), target_names=CLASSES, digits=3))
    sub = pd.DataFrame({"id": test_ids, "label": [CLASSES[i] for i in blend_te.argmax(1)]})
    sub.to_csv(SUBMISSIONS / "probe_crop5_lr_mlp.csv", index=False)
    print("Wrote submissions/probe_crop5_lr_mlp.csv counts:", sub["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
