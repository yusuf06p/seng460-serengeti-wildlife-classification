"""Evaluate 2-stage animal-crop probes on StratifiedGroupKFold CV and write submissions."""
import numpy as np
import pandas as pd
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


def eval_combo(names, Cs, train_y, groups, test_ids, tag=None):
    X = np.concatenate([load_block(n, "train") for n in names], axis=1)
    Xt = np.concatenate([load_block(n, "test") for n in names], axis=1)
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=0)

    best = None
    for C in Cs:
        oof = np.zeros((len(train_y), len(CLASSES)), dtype=np.float32)
        fold_scores = []
        for tr, va in splitter.split(X, train_y, groups):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X[tr], train_y[tr])
            oof[va] = m.predict_proba(X[va])
            fold_scores.append(f1_score(train_y[va], oof[va].argmax(1), average="macro"))
        sc = f1_score(train_y, oof.argmax(1), average="macro")
        if best is None or sc > best[0]:
            best = (sc, C, oof, fold_scores)

    sc, C, oof, fold_scores = best
    print(f"[{tag or '+'.join(names):42s}] dim={X.shape[1]:5d}  best C={C:<6}  OOF F1={sc:.5f}  folds={[round(s,4) for s in fold_scores]}", flush=True)

    if tag:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X, train_y)
        pt = m.predict_proba(Xt)
        np.save(FEATURES / f"oof_{tag}.npy", oof)
        np.save(FEATURES / f"testprob_{tag}.npy", pt)
        sub = pd.DataFrame({"id": test_ids, "label": [CLASSES[i] for i in pt.argmax(1)]})
        sub.to_csv(SUBMISSIONS / f"{tag}.csv", index=False)
        print(f"  -> wrote submissions/{tag}.csv  counts={sub['label'].value_counts().to_dict()}", flush=True)
    return sc, oof


def main():
    train = load_split("train")
    test = load_split("test")
    y = train["y"].to_numpy()
    groups = np.load(FEATURES / "groups_train.npy")
    test_ids = test["id"]

    eval_combo(["bioclip2_crop"], [0.005, 0.01, 0.02], y, groups, test_ids)
    eval_combo(["dinov2_l_crop"], [0.002, 0.005, 0.01], y, groups, test_ids)
    eval_combo(["dinov2_l_crop", "bioclip2_crop", "det_tabular"], [0.002, 0.005, 0.01], y, groups, test_ids, tag="probe_crop_dinov2l+bioclip2+det")
    sc_all, oof_all = eval_combo(
        ["dinov2_l_crop", "bioclip2_crop", "dinov2_l672", "clip_l336", "det_tabular"],
        [0.001, 0.002, 0.005],
        y, groups, test_ids,
        tag="probe_crop+full_dinov2l+bioclip2+clip+det",
    )
    print("\nClassification report (crop+full):")
    print(classification_report(y, oof_all.argmax(1), target_names=CLASSES, digits=3))


if __name__ == "__main__":
    main()
