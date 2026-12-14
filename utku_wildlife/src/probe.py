"""Linear probe (logistic regression) on frozen features.

Reports macro F1 with group-aware CV (approximate cameras, see groups.py) next to a
plain stratified CV, fits on all training data and writes a submission.

Usage:
    uv run python src/probe.py --feats dinov2_l clip_l336 --C 0.5
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pd.set_option("display.width", 200)
from common import CLASSES, FEATURES, SUBMISSIONS, load_split


def load_feats(names, split):
    parts = []
    for n in names:
        f = np.load(FEATURES / f"{n}_{split}.npy")
        parts.append(f / np.linalg.norm(f, axis=1, keepdims=True))
    return np.concatenate(parts, axis=1)


def make_model(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def cv(X, y, C, splitter, groups=None):
    oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    scores = []
    for tr, va in splitter.split(X, y, groups):
        m = make_model(C).fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])
        scores.append(f1_score(y[va], oof[va].argmax(1), average="macro"))
    return oof, np.array(scores)


def main(feats, Cs, out_name):
    train, test = load_split("train"), load_split("test")
    X, Xt, y = load_feats(feats, "train"), load_feats(feats, "test"), train["y"].to_numpy()
    groups = np.load(FEATURES / "groups_train.npy")
    print(f"features {feats}: dim {X.shape[1]}")

    best = None
    for C in Cs:
        _, s_rand = cv(X, y, C, StratifiedKFold(5, shuffle=True, random_state=0))
        oof, s_grp = cv(X, y, C, StratifiedGroupKFold(5, shuffle=True, random_state=0), groups)
        print(f"C={C:<6} random-CV F1 {s_rand.mean():.4f}   group-CV F1 {s_grp.mean():.4f} "
              f"(folds {np.round(s_grp, 3).tolist()})")
        if best is None or s_grp.mean() > best[1]:
            best = (C, s_grp.mean(), oof)

    C, score, oof = best
    print(f"\nbest C={C}  group-CV macro F1 = {score:.4f}\n")
    print(classification_report(y, oof.argmax(1), target_names=CLASSES, digits=3))
    print("confusion (rows=true):\n", pd.DataFrame(confusion_matrix(y, oof.argmax(1)),
                                                   index=CLASSES, columns=CLASSES))

    model = make_model(C).fit(X, y)
    pt = model.predict_proba(Xt)
    tag = out_name or "probe_" + "+".join(feats)
    np.save(FEATURES / f"oof_{tag}.npy", oof)
    np.save(FEATURES / f"testprob_{tag}.npy", pt)
    SUBMISSIONS.mkdir(exist_ok=True)
    sub = pd.DataFrame({"id": test["id"], "label": [CLASSES[i] for i in pt.argmax(1)]})
    path = SUBMISSIONS / f"{tag}.csv"
    sub.to_csv(path, index=False)
    print(f"\nwrote {path}  prediction counts: {sub['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", nargs="+", required=True)
    ap.add_argument("--C", nargs="+", type=float, default=[0.05, 0.2, 1.0])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(a.feats, a.C, a.out)
