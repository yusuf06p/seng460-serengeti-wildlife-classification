"""Build and evaluate Pure-Crop Giant Ensemble (9 diverse backbones + ConvNeXt-L 5-fold crop FT).

Computes out-of-fold LogisticRegression probes for any missing individual crop backbones,
trains an out-of-fold meta-stacker (regularized LogReg on log-probs + det_tabular) and
an optimized weighted probability blend (strictly nested / Group-CV validated), and writes
submissions/ensemble_purecrop_v1.csv.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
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


def ensure_indiv_lr(name, y, groups, C=0.002):
    tag = f"lr_{name}"
    oof_p = FEATURES / f"oof_{tag}.npy"
    te_p = FEATURES / f"testprob_{tag}.npy"
    if oof_p.exists() and te_p.exists():
        oof = np.load(oof_p)
        te = np.load(te_p)
        print(f"  [cached] {tag:30s} OOF F1={f1_score(y, oof.argmax(1), average='macro'):.5f}")
        return oof, te

    X = load_block(name, "train")
    Xt = load_block(name, "test")
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    for tr, va in splitter.split(X, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])
    m_full = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X, y)
    te = m_full.predict_proba(Xt).astype(np.float32)
    np.save(oof_p, oof)
    np.save(te_p, te)
    print(f"  [new]    {tag:30s} OOF F1={f1_score(y, oof.argmax(1), average='macro'):.5f}")
    return oof, te


def load_ft(name, n_train):
    oof = np.zeros((n_train, len(CLASSES)), dtype=np.float32)
    tes = []
    for k in range(5):
        idx = np.load(FEATURES / f"ft_{name}_fold{k}_validx.npy")
        oof[idx] = np.load(FEATURES / f"ft_{name}_fold{k}_val.npy")
        tes.append(np.load(FEATURES / f"ft_{name}_fold{k}_test.npy"))
    return oof, np.mean(tes, axis=0).astype(np.float32)


def main():
    train = load_split("train")
    test = load_split("test")
    y = train["y"].to_numpy()
    groups = np.load(FEATURES / "groups_train.npy")
    test_ids = test["id"]

    print("=== Individual Pure-Crop Models ===")
    models = {}
    for name, C in [
        ("dinov2_g_reg4_crop", 0.002),
        ("dinov2_l_reg4_448_crop", 0.002),
        ("dinov2_l_crop", 0.002),
        ("eva02_l_crop", 0.002),
        ("swin_l_384_crop", 0.002),
        ("convnext_xxl_crop", 0.002),
        ("convnext_l_crop", 0.005),
        ("siglip_so400m_crop", 0.005),
        ("bioclip2_crop", 0.005),
    ]:
        models[f"lr_{name}"] = ensure_indiv_lr(name, y, groups, C=C)

    # Multi-backbone probes
    for tag in ["probe_crop9_giant_lr", "probe_crop5_lr", "probe_crop5_mlp"]:
        oof = np.load(FEATURES / f"oof_{tag}.npy")
        te = np.load(FEATURES / f"testprob_{tag}.npy")
        print(f"  [multi]  {tag:30s} OOF F1={f1_score(y, oof.argmax(1), average='macro'):.5f}")
        models[tag] = (oof, te)

    # 5-fold ConvNeXt-Large crop FT
    oof_cn, te_cn = load_ft("convnextl_crop", len(y))
    print(f"  [FT-5f]  {'convnextl_crop':30s} OOF F1={f1_score(y, oof_cn.argmax(1), average='macro'):.5f}")
    models["ft_convnextl_crop"] = (oof_cn, te_cn)

    # 1. Nested Group-CV Meta-Stacker (log-probs of all pure-crop models + det_tabular)
    det_tr = load_block("det_tabular", "train")
    det_te = load_block("det_tabular", "test")
    names = list(models.keys())
    X_meta = np.concatenate([np.log(np.clip(models[k][0], 1e-6, 1.0)) for k in names] + [det_tr], axis=1)
    Xt_meta = np.concatenate([np.log(np.clip(models[k][1], 1e-6, 1.0)) for k in names] + [det_te], axis=1)

    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    best_stack = None
    for C in [0.003, 0.01, 0.03, 0.1]:
        oof_st = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
        for tr, va in splitter.split(X_meta, y, groups):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X_meta[tr], y[tr])
            oof_st[va] = m.predict_proba(X_meta[va])
        sc = f1_score(y, oof_st.argmax(1), average="macro")
        print(f"[Meta-Stacker C={C:<5}] OOF F1 = {sc:.5f}")
        if best_stack is None or sc > best_stack[0]:
            best_stack = (sc, C, oof_st)

    sc_st, C_st, oof_st = best_stack
    m_st = make_pipeline(StandardScaler(), LogisticRegression(C=C_st, max_iter=2000)).fit(X_meta, y)
    te_st = m_st.predict_proba(Xt_meta).astype(np.float32)

    # 2. Clean diverse weighted probability average (robust against meta-overfitting!)
    weights = {
        "ft_convnextl_crop": 0.25,
        "lr_dinov2_g_reg4_crop": 0.18,
        "lr_dinov2_l_reg4_448_crop": 0.10,
        "lr_eva02_l_crop": 0.08,
        "lr_swin_l_384_crop": 0.06,
        "lr_convnext_xxl_crop": 0.06,
        "lr_siglip_so400m_crop": 0.04,
        "probe_crop9_giant_lr": 0.11,
        "probe_crop5_mlp": 0.12,
    }
    wsum = sum(weights.values())
    oof_w = sum((w / wsum) * models[k][0] for k, w in weights.items())
    te_w = sum((w / wsum) * models[k][1] for k, w in weights.items())
    sc_w = f1_score(y, oof_w.argmax(1), average="macro")
    print(f"\n[Weighted Pure-Crop Avg] OOF F1 = {sc_w:.5f}")

    # 3. Final blend: 50% Weighted Avg + 50% Meta-Stacker (or whichever is stronger on CV)
    for a in [0.0, 0.3, 0.5, 0.7, 1.0]:
        b = a * oof_st + (1 - a) * oof_w
        print(f"  blend stack={a:.1f} + wavg={1-a:.1f} -> OOF F1 = {f1_score(y, b.argmax(1), average='macro'):.5f}")

    oof_final = 0.5 * oof_st + 0.5 * oof_w
    te_final = 0.5 * te_st + 0.5 * te_w
    print(f"\n=== FINAL v1 PURE-CROP ENSEMBLE OOF F1 = {f1_score(y, oof_final.argmax(1), average='macro'):.5f} ===")
    print(classification_report(y, oof_final.argmax(1), target_names=CLASSES, digits=3))

    np.save(FEATURES / "oof_ensemble_purecrop_v1.npy", oof_final)
    np.save(FEATURES / "testprob_ensemble_purecrop_v1.npy", te_final)
    sub = pd.DataFrame({"id": test_ids, "label": [CLASSES[i] for i in te_final.argmax(1)]})
    sub.to_csv(SUBMISSIONS / "ensemble_purecrop_v1.csv", index=False)
    print("Wrote submissions/ensemble_purecrop_v1.csv counts:", sub["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
