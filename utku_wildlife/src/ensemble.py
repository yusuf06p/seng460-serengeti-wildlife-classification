"""Blend the frozen-feature probe with fine-tuned runs and write a submission.

The probe's out-of-fold predictions use the same StratifiedGroupKFold split as
train.py, so blends are scored only on validation images neither model trained on.

Usage:
    uv run python src/ensemble.py --probe probe_dinov2_l+clip_l336 --runs dinov2b
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import CLASSES, FEATURES, SUBMISSIONS, load_split


def load_run(name):
    """Return (val_idx, val_probs, test_probs_mean) over the folds that exist."""
    idx, val, test = [], [], []
    for k in range(5):
        p = FEATURES / f"ft_{name}_fold{k}_val.npy"
        if p.exists():
            idx.append(np.load(FEATURES / f"ft_{name}_fold{k}_validx.npy"))
            val.append(np.load(p))
            test.append(np.load(FEATURES / f"ft_{name}_fold{k}_test.npy"))
    if not idx:
        raise FileNotFoundError(f"no folds found for run {name}")
    print(f"{name}: {len(idx)} fold(s)")
    return np.concatenate(idx), np.concatenate(val), np.mean(test, axis=0)


def main(probe, runs, out):
    y = load_split("train")["y"].to_numpy()
    test_ids = load_split("test")["id"]
    p_oof, p_test = np.load(FEATURES / f"oof_{probe}.npy"), np.load(FEATURES / f"testprob_{probe}.npy")

    loaded = [load_run(r) for r in runs]
    common = set(loaded[0][0])
    for idx, _, _ in loaded[1:]:
        common &= set(idx)
    common = np.array(sorted(common))
    ft_val = np.mean([pd.DataFrame(v, index=i).loc[common].to_numpy() for i, v, _ in loaded], axis=0)
    ft_test = np.mean([t for _, _, t in loaded], axis=0)
    yc, pc = y[common], p_oof[common]

    def f1(p):
        return f1_score(yc, p.argmax(1), average="macro")

    print(f"scored on {len(common)} validation images")
    print(f"  probe only     {f1(pc):.4f}")
    print(f"  fine-tune only {f1(ft_val):.4f}")
    best = max(((w, f1(w * ft_val + (1 - w) * pc)) for w in np.linspace(0, 1, 11)), key=lambda t: t[1])
    for w in (0.3, 0.5, 0.7):
        print(f"  blend w_ft={w:.1f} {f1(w * ft_val + (1 - w) * pc):.4f}")
    print(f"  best w_ft={best[0]:.1f}  {best[1]:.4f}")

    w = best[0]
    pt = w * ft_test + (1 - w) * p_test
    SUBMISSIONS.mkdir(exist_ok=True)
    tag = out or f"blend_{'+'.join(runs)}_w{w:.1f}"
    sub = pd.DataFrame({"id": test_ids, "label": [CLASSES[i] for i in pt.argmax(1)]})
    sub.to_csv(SUBMISSIONS / f"{tag}.csv", index=False)
    print(f"wrote submissions/{tag}.csv  counts {sub['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="probe_dinov2_l+clip_l336")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(a.probe, a.runs, a.out)
