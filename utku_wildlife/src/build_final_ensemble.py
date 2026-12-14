"""Train 5-seed regularized MLP on all 13 pure-crop backbones + build Final Pure-Crop Mega-Ensemble.

Combines:
- 13 diverse pure-crop frozen backbones (individual LR probes + 13-model combined LR + 5-seed MLP):
  DINOv2-Giant-Reg4 (4v), DINOv2-Large-Reg4-448 (4v), DINOv2-Large, EVA-02-L-448 (4v),
  EVA-02-L, Swin-Large-384 (4v), CAFormer-B36 (4v), ConvNeXt-XXLarge (4v), ConvNeXt-Large,
  SigLIP2-SO400M, SigLIP1-SO400M (4v), OpenAI CLIP L/14-336 crop (4v), BioCLIP-2 + det_tabular.
- 5-fold ConvNeXt-Large animal-crop fine-tune (4-view TTA).
- 4-fold EVA-02-Large (336) animal-crop fine-tune (4-view TTA, folds 0-3).

Strictly validates arithmetic vs geometric (log-prob) blending and ensemble weights on
StratifiedGroupKFold CV (evaluating on all 4,797 validation images covered by every model,
and also checking full 6,000 OOF for 5-fold models). Writes submissions/ensemble_purecrop_final.csv.
"""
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


ALL_CROP_FEATS = [
    "dinov2_g_reg4_crop",
    "dinov2_l_reg4_448_crop",
    "dinov2_l_crop",
    "eva02_l_448_4v_crop",
    "swin_l_384_crop",
    "caformer_b36_crop",
    "convnext_xxl_crop",
    "convnext_l_crop",
    "siglip_so400m_crop",
    "siglip1_so400m_crop",
    "clip_l336_crop",
    "bioclip2_crop",
    "det_tabular",
]


def load_block(name, split):
    arr = np.load(FEATURES / f"{name}_{split}.npy").astype(np.float32)
    if name == "det_tabular":
        return arr
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)


def train_giant_mlp(y, groups, seeds=(0, 1, 2, 3, 4)):
    tag = "probe_crop13_giant_mlp"
    oof_p = FEATURES / f"oof_{tag}.npy"
    te_p = FEATURES / f"testprob_{tag}.npy"
    if oof_p.exists() and te_p.exists():
        oof, te = np.load(oof_p), np.load(te_p)
        print(f"[cached] {tag}: OOF F1 = {f1_score(y, oof.argmax(1), average='macro'):.5f}", flush=True)
        return oof, te

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = np.concatenate([load_block(n, "train") for n in ALL_CROP_FEATS], axis=1)
    Xt = np.concatenate([load_block(n, "test") for n in ALL_CROP_FEATS], axis=1)
    print(f"Training {tag} on {X.shape} ({len(seeds)} seeds, device={device})...", flush=True)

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
                nn.Dropout(0.5),
                nn.Linear(X.shape[1], 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.45),
                nn.Linear(512, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(128, len(CLASSES)),
            ).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=6e-4, weight_decay=3e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)

            best_f1 = -1.0
            best_vp = None
            best_tp = None
            bs = 128
            for _ in range(35):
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
                if vf1 > best_f1:
                    best_f1 = vf1
                    best_vp = vp
                    with torch.no_grad():
                        best_tp = F.softmax(net(Xte), dim=-1).cpu().numpy()
            oof[va] = best_vp
            test_preds += best_tp / 5.0

        print(f"  seed {seed} OOF F1 = {f1_score(y, oof.argmax(1), average='macro'):.5f}", flush=True)
        oof_total += oof / len(seeds)
        test_total += test_preds / len(seeds)

    sc = f1_score(y, oof_total.argmax(1), average="macro")
    print(f"[MLP {tag}] 5-seed OOF F1 = {sc:.5f}", flush=True)
    np.save(oof_p, oof_total)
    np.save(te_p, test_total)
    return oof_total, test_total


def load_ft_partial(name, n_train):
    oof = np.zeros((n_train, len(CLASSES)), dtype=np.float32)
    mask = np.zeros(n_train, dtype=bool)
    tes = []
    for k in range(5):
        p = FEATURES / f"ft_{name}_fold{k}_val.npy"
        if p.exists():
            idx = np.load(FEATURES / f"ft_{name}_fold{k}_validx.npy")
            oof[idx] = np.load(p)
            mask[idx] = True
            tes.append(np.load(FEATURES / f"ft_{name}_fold{k}_test.npy"))
    return oof, mask, np.mean(tes, axis=0).astype(np.float32), len(tes)


def geom_blend(probs_list, weights):
    w = np.array(weights, dtype=np.float64)
    w /= w.sum()
    logp = sum(wi * np.log(np.clip(p, 1e-6, 1.0)) for wi, p in zip(w, probs_list))
    logp -= logp.max(axis=1, keepdims=True)
    e = np.exp(logp)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def arith_blend(probs_list, weights):
    w = np.array(weights, dtype=np.float64)
    w /= w.sum()
    return sum(wi * p for wi, p in zip(w, probs_list)).astype(np.float32)


def main():
    train = load_split("train")
    test = load_split("test")
    y = train["y"].to_numpy()
    groups = np.load(FEATURES / "groups_train.npy")
    test_ids = test["id"]

    # 1. Train 5-seed Giant Pure-Crop MLP on all 13 crop backbones
    oof_mlp13, te_mlp13 = train_giant_mlp(y, groups)

    # 2. Load all pure-crop models
    oof_cn, mask_cn, te_cn, n_cn = load_ft_partial("convnextl_crop", len(y))
    oof_ev, mask_ev, te_ev, n_ev = load_ft_partial("eva02l_crop", len(y))
    m_common = mask_cn & mask_ev
    print(f"\nLoaded convnextl_crop ({n_cn} folds) & eva02l_crop ({n_ev} folds); common val samples = {m_common.sum()}")

    # Group 1: Frozen Pure-Crop Linear Probes (diverse architectures, 4-view TTA)
    lr_weights = {
        "lr_dinov2_g_reg4_crop": 0.24,
        "lr_dinov2_l_reg4_448_crop": 0.13,
        "lr_eva02_l_448_4v_crop": 0.13,
        "lr_swin_l_384_crop": 0.09,
        "lr_caformer_b36_crop": 0.09,
        "lr_convnext_xxl_crop": 0.09,
        "lr_siglip_so400m_crop": 0.05,
        "lr_siglip1_so400m_crop": 0.04,
        "probe_crop9_giant_lr": 0.14,
    }
    oof_lr_ens = arith_blend([np.load(FEATURES / f"oof_{k}.npy") for k in lr_weights], list(lr_weights.values()))
    te_lr_ens = arith_blend([np.load(FEATURES / f"testprob_{k}.npy") for k in lr_weights], list(lr_weights.values()))

    # Group 2: Multi-Seed Pure-Crop MLPs (13-model + 5-model)
    oof_mlp5 = np.load(FEATURES / "oof_probe_crop5_mlp.npy")
    te_mlp5 = np.load(FEATURES / "testprob_probe_crop5_mlp.npy")
    oof_mlp_ens = 0.70 * oof_mlp13 + 0.30 * oof_mlp5
    te_mlp_ens = 0.70 * te_mlp13 + 0.30 * te_mlp5

    # Report each pillar on common 4-fold val set (and 6000 where available)
    yc = y[m_common]
    print("\n=== Pillar OOF Macro F1 (on 4,797 common val images | full 6,000) ===")
    print(f"  Prev Best v1 (0.861 LB) : {f1_score(yc, np.load(FEATURES / 'oof_ensemble_purecrop_wavg_v1.npy')[m_common].argmax(1), average='macro'):.5f} | {f1_score(y, np.load(FEATURES / 'oof_ensemble_purecrop_wavg_v1.npy').argmax(1), average='macro'):.5f}")
    print(f"  Pillar 1 (13-crop LRs)  : {f1_score(yc, oof_lr_ens[m_common].argmax(1), average='macro'):.5f} | {f1_score(y, oof_lr_ens.argmax(1), average='macro'):.5f}")
    print(f"  Pillar 2 (Giant MLPs)   : {f1_score(yc, oof_mlp_ens[m_common].argmax(1), average='macro'):.5f} | {f1_score(y, oof_mlp_ens.argmax(1), average='macro'):.5f}")
    print(f"  Pillar 3 (ConvNeXt-L FT): {f1_score(yc, oof_cn[m_common].argmax(1), average='macro'):.5f} | {f1_score(y, oof_cn.argmax(1), average='macro'):.5f}")
    print(f"  Pillar 4 (EVA-02-L FT)  : {f1_score(yc, oof_ev[m_common].argmax(1), average='macro'):.5f} | (4 folds)")

    # Grid search clean, well-regularized weights across the 4 orthogonal pillars
    pillars_oof = [oof_lr_ens[m_common], oof_mlp_ens[m_common], oof_cn[m_common], oof_ev[m_common]]
    pillars_te = [te_lr_ens, te_mlp_ens, te_cn, te_ev]

    best_arith = (-1.0, None)
    best_geom = (-1.0, None)
    for w_lr in [0.20, 0.25, 0.30, 0.35]:
        for w_mlp in [0.15, 0.20, 0.25]:
            for w_cn in [0.15, 0.20, 0.25]:
                w_ev = round(1.0 - w_lr - w_mlp - w_cn, 4)
                if w_ev < 0.20 or w_ev > 0.45:
                    continue
                ws = [w_lr, w_mlp, w_cn, w_ev]
                pa = arith_blend(pillars_oof, ws)
                pg = geom_blend(pillars_oof, ws)
                fa = f1_score(yc, pa.argmax(1), average="macro")
                fg = f1_score(yc, pg.argmax(1), average="macro")
                if fa > best_arith[0]:
                    best_arith = (fa, ws)
                if fg > best_geom[0]:
                    best_geom = (fg, ws)

    print(f"\nBest Arithmetic 4-Pillar Blend: F1 = {best_arith[0]:.5f}  weights (LR, MLP, ConvNeXt-FT, EVA02-FT) = {best_arith[1]}")
    print(f"Best Geometric  4-Pillar Blend: F1 = {best_geom[0]:.5f}  weights (LR, MLP, ConvNeXt-FT, EVA02-FT) = {best_geom[1]}")

    if best_geom[0] > best_arith[0]:
        mode = "geometric"
        ws = best_geom[1]
        oof_final_c = geom_blend(pillars_oof, ws)
        te_final = geom_blend(pillars_te, ws)
        best_f1 = best_geom[0]
    else:
        mode = "arithmetic"
        ws = best_arith[1]
        oof_final_c = arith_blend(pillars_oof, ws)
        te_final = arith_blend(pillars_te, ws)
        best_f1 = best_arith[0]

    print(f"\n=== FINAL PURE-CROP MEGA-ENSEMBLE ({mode}, weights={ws}) ===")
    print(f"Common 4-fold OOF Macro F1 = {best_f1:.5f} (vs v1 0.861 LB = {f1_score(yc, np.load(FEATURES / 'oof_ensemble_purecrop_wavg_v1.npy')[m_common].argmax(1), average='macro'):.5f})")
    print(classification_report(yc, oof_final_c.argmax(1), target_names=CLASSES, digits=3))

    # Compare test predictions vs v1 (0.861 LB)
    v1_sub = pd.read_csv(SUBMISSIONS / "ensemble_purecrop_wavg_v1.csv")
    final_labels = [CLASSES[i] for i in te_final.argmax(1)]
    sub = pd.DataFrame({"id": test_ids, "label": final_labels})
    sub.to_csv(SUBMISSIONS / "ensemble_purecrop_final.csv", index=False)
    np.save(FEATURES / "testprob_ensemble_purecrop_final.npy", te_final)

    diff = (sub["label"] != v1_sub["label"]).sum()
    print(f"Wrote submissions/ensemble_purecrop_final.csv")
    print(f"  Prediction counts: {sub['label'].value_counts().to_dict()}")
    print(f"  Diff vs v1 (0.861 LB): {diff} / {len(sub)} test images changed ({100*diff/len(sub):.1f}%)")


if __name__ == "__main__":
    main()
