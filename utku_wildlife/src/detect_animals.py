"""Local animal detector using GroundingDINO-base (public pretrained, NO Snapshot Serengeti).

Detects animals in all 6000 train + 1800 test images (with bottom 18px strip removed),
saves top-5 normalized boxes and confidence scores to features/gdino_detections.npz,
and prints empty-vs-animal ROC-AUC on train.csv.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from common import FEATURES, STRIP_PX, load_split

MODEL_ID = "IDEA-Research/grounding-dino-base"
TEXT_PROMPT = "animal. antelope. gazelle. deer. wildebeest. mammal."
BATCH_SIZE = 16
TOP_K = 5


def run_split(model, processor, device, df: pd.DataFrame, split_name: str):
    n = len(df)
    paths = df["path"].tolist()
    boxes_out = np.zeros((n, TOP_K, 4), dtype=np.float32)
    scores_out = np.zeros((n, TOP_K), dtype=np.float32)

    t0 = time.time()
    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        imgs, sizes = [], []
        for p in paths[start:end]:
            im = Image.open(p).convert("RGB")
            w, h = im.size
            im = im.crop((0, 0, w, h - STRIP_PX))
            imgs.append(im)
            sizes.append((h - STRIP_PX, w))

        inputs = processor(
            images=imgs,
            text=[TEXT_PROMPT] * len(imgs),
            return_tensors="pt",
            padding=True,
        ).to(device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(**inputs)

        try:
            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=0.05,
                text_threshold=0.05,
                target_sizes=sizes,
            )
        except TypeError:
            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=0.05,
                text_threshold=0.05,
                target_sizes=sizes,
            )

        for i, (res, (h, w)) in enumerate(zip(results, sizes)):
            sc = res["scores"].detach().float().cpu().numpy()
            bx = res["boxes"].detach().float().cpu().numpy()
            if len(sc) == 0:
                continue
            order = np.argsort(-sc)[:TOP_K]
            sc = sc[order]
            bx = bx[order]
            bx[:, [0, 2]] = np.clip(bx[:, [0, 2]] / w, 0.0, 1.0)
            bx[:, [1, 3]] = np.clip(bx[:, [1, 3]] / h, 0.0, 1.0)
            k = len(sc)
            scores_out[start + i, :k] = sc
            boxes_out[start + i, :k] = bx

        if (start // BATCH_SIZE) % 20 == 0 or end == n:
            elapsed = time.time() - t0
            rate = end / max(elapsed, 1e-6)
            print(f"[{split_name}] {end}/{n} ({rate:.1f} img/s, elapsed {elapsed:.1f}s)", flush=True)

    return boxes_out, scores_out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)

    train_df = load_split("train")
    test_df = load_split("test")

    print(f"Loading {MODEL_ID}...", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.image_processor.size = {"shortest_edge": 448, "longest_edge": 640}
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(device).eval()

    tr_boxes, tr_scores = run_split(model, processor, device, train_df, "train")
    te_boxes, te_scores = run_split(model, processor, device, test_df, "test")

    out_path = FEATURES / "gdino_detections.npz"
    np.savez_compressed(
        out_path,
        train_ids=train_df["id"].to_numpy(),
        train_boxes=tr_boxes,
        train_scores=tr_scores,
        test_ids=test_df["id"].to_numpy(),
        test_boxes=te_boxes,
        test_scores=te_scores,
    )
    print(f"Saved {out_path}", flush=True)

    is_animal = (train_df["label"] != "empty").astype(int).to_numpy()
    max_sc = tr_scores[:, 0]
    auc = roc_auc_score(is_animal, max_sc)
    print(f"\n=== SANITY CHECK (train) ===")
    print(f"Empty vs Animal ROC-AUC (top-1 score): {auc:.5f}")
    for thr in [0.15, 0.20, 0.25, 0.30, 0.35]:
        rec_animal = (max_sc[is_animal == 1] >= thr).mean()
        fp_empty = (max_sc[is_animal == 0] >= thr).mean()
        print(f"  thr={thr:.2f}: animal recall={rec_animal:.4f}, empty FP={fp_empty:.4f}")
    print(f"Test max_score quantiles: {np.quantile(te_scores[:, 0], [0.1, 0.2, 0.5, 0.8, 0.9]).round(3)}")


if __name__ == "__main__":
    main()
