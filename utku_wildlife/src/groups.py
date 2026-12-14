"""Approximate camera groups for honest cross-validation.

The test set comes from unseen cameras, but train.csv has no camera id. Images from
the same camera share a background, so we cluster tiny grayscale thumbnails (the
scene layout dominates them; animals are usually small) and use the cluster as the
CV group. Saves features/groups_train.npy.

Usage: uv run python src/groups.py [--k 60]
"""
import argparse

import numpy as np
from PIL import Image, ImageOps
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from tqdm import tqdm

from common import FEATURES, load_split


def thumbnail(path: str) -> np.ndarray:
    im = ImageOps.grayscale(Image.open(path)).resize((32, 24), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32).ravel()
    return (a - a.mean()) / (a.std() + 1e-6)  # ignore day/night brightness shifts


def main(k: int):
    df = load_split("train")
    X = np.stack([thumbnail(p) for p in tqdm(df["path"], desc="thumbnails")])
    Z = PCA(n_components=50, random_state=0).fit_transform(X)
    groups = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Z)
    FEATURES.mkdir(exist_ok=True)
    np.save(FEATURES / "groups_train.npy", groups)
    sizes = np.bincount(groups)
    print(f"{k} groups, size min/median/max = {sizes.min()}/{int(np.median(sizes))}/{sizes.max()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=60)
    main(ap.parse_args().k)
