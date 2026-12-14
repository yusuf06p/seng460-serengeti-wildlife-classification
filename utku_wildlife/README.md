# SENG 460 — Wildlife Camera-Trap Classification

Kaggle InClass competition: classify camera-trap images into 6 classes
(`gazellethomsons`, `gazellegrants`, `impala`, `hartebeest`, `wildebeest`, `empty`).

- **Metric:** macro F1
- **Submission:** `id,label` (label = class name)
- **Key challenge:** test images come from cameras unseen in training → generalize across backgrounds.
- **Rules:** only public pretrained weights; no other Snapshot Serengeti/Safari data; no hand-labeling test; 5 subs/day.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU (CUDA 13 wheels).

```
uv sync
uv run python -c "import torch; print(torch.cuda.is_available())"
```

## Pipeline

```
uv run python src/groups.py                          # approximate camera groups for CV
uv run python src/features.py --model dinov2_l       # frozen embeddings
uv run python src/features.py --model clip_l336
uv run python src/probe.py --feats dinov2_l clip_l336 --C 0.005 0.01 0.02
uv run python src/train.py --fold all --name dinov2b # fine-tune (~35 min/fold on RTX 4060)
uv run python src/ensemble.py --runs dinov2b         # blend probe + fine-tune, write submission
```

All CV uses the same `StratifiedGroupKFold` split, so out-of-fold scores are comparable.

[`seng460_wildlife.ipynb`](seng460_wildlife.ipynb) is the report notebook: it walks through
the data, validation split, probe, fine-tuning, ensemble and submission, loading the saved
outputs of the steps above (flags at the top recompute them).

## Data

Competition data must **not** be committed (competition rules forbid redistribution).
Place it locally under `data/`:

```
data/
  train/          # 6000 .jpg
  test/           # 1800 .jpg
  train.csv       # id,label (from webonline)
  sample_submission.csv
```
