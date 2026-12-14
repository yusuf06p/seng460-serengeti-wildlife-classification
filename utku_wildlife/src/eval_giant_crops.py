"""Align giant crop embeddings from Kaggle and evaluate individual + combined pure-crop probes."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CLASSES, FEATURES, SUBMISSIONS, load_split


def align_kaggle_giant():
    src = Path("kaggle_outputs/crop_giant")
    tr_ids_src = np.load(src / "train_ids.npy", allow_pickle=True)
    te_ids_src = np.load(src / "test_ids.npy", allow_pickle=True)
    tr_df = load_split("train")
    te_df = load_split("test")
    assert (tr_ids_src == tr_df["id"].to_numpy()).all()
    assert (te_ids_src == te_df["id"].to_numpy()).all()
    for name in ["dinov2_g_reg4_crop", "dinov2_l_reg4_448_crop", "swin_l_384_crop", "convnext_xxl_crop"]:
        for sp in ["train", "test"]:
            dst = FEATURES / f"{name}_{sp}.npy"
            if not dst.exists():
                np.save(dst, np.load(src / f"{name}_{sp}.npy"))
                print(f"Copied {dst.name}")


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
    print(f"[LR {(tag or '+'.join(names)):36s}] dim={X.shape[1]:5d} C={C:<7} OOF F1={sc:.5f}", flush=True)
    if tag:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X, y)
        pt = m.predict_proba(Xt)
        np.save(FEATURES / f"oof_{tag}.npy", oof)
        np.save(FEATURES / f"testprob_{tag}.npy", pt)
    return sc, oof


def main():
    align_kaggle_giant()
    train = load_split("train")
    test = load_split("test")
    y = train["y"].to_numpy()
    groups = np.load(FEATURES / "groups_train.npy")
    test_ids = test["id"]

    # Individual giant crop models
    for name in ["dinov2_g_reg4_crop", "dinov2_l_reg4_448_crop", "swin_l_384_crop", "convnext_xxl_crop"]:
        eval_lr([name], [0.001, 0.002, 0.005], y, groups, test_ids, tag=f"lr_{name}")

    # Combined 9-model Pure-Crop Mega-Probe (all diverse architectures!)
    all_crops = [
        "dinov2_g_reg4_crop",
        "dinov2_l_reg4_448_crop",
        "siglip_so400m_crop",
        "eva02_l_crop",
        "swin_l_384_crop",
        "convnext_xxl_crop",
        "convnext_l_crop",
        "bioclip2_crop",
        "det_tabular",
    ]
    sc_all, oof_all = eval_lr(all_crops, [0.0002, 0.0005, 0.001], y, groups, test_ids, tag="probe_crop9_giant_lr")

    # Also evaluate average of individual crop LR probes (less high-dim overfitting!)
    indiv_tags = [
        "lr_dinov2_g_reg4_crop",
        "lr_dinov2_l_reg4_448_crop",
        "lr_swin_l_384_crop",
        "lr_convnext_xxl_crop",
        "probe_crop5_lr",
        "probe_crop5_mlp",
        "probe_crop9_giant_lr",
    ]
    oof_ens = np.mean([np.load(FEATURES / f"oof_{t}.npy") for t in indiv_tags], axis=0)
    print(f"[AVG 7 crop probes] OOF F1 = {f1_score(y, oof_ens.argmax(1), average='macro'):.5f}")

    # Combine with convnextl_crop 5-fold FT
    oof_cn = np.zeros((len(y), 6), dtype=np.float32)
    for k in range(5):
        idx = np.load(FEATURES / f"ft_convnextl_crop_fold{k}_validx.npy")
        oof_cn[idx] = np.load(FEATURES / f"ft_convnextl_crop_fold{k}_val.npy")
    for w in [0.2, 0.3, 0.4]:
        b = w * oof_cn + (1 - w) * oof_ens
        print(f"  + convnextl_crop FT (w={w:.1f}): OOF F1 = {f1_score(y, b.argmax(1), average='macro'):.5f}")


if __name__ == "__main__":
    main()
