from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FEATURES = ROOT / "features"
SUBMISSIONS = ROOT / "submissions"

STRIP_PX = 18  # bottom rows holding the camera brand / timestamp bar

CLASSES = [
    "empty",
    "gazellegrants",
    "gazellethomsons",
    "hartebeest",
    "impala",
    "wildebeest",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def load_split(split: str) -> pd.DataFrame:
    """Return a DataFrame with columns id, path (and label/y for train)."""
    if split == "train":
        df = pd.read_csv(DATA / "train.csv")
        df["y"] = df["label"].map(CLASS_TO_IDX)
    elif split == "test":
        df = pd.read_csv(DATA / "sample_submission.csv")[["id"]]
    else:
        raise ValueError(split)
    df["path"] = df["id"].map(lambda i: str(DATA / split / f"{i}.jpg"))
    return df
