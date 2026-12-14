"""Run general-purpose open-vocabulary animal detection (GroundingDINO-base) on SENG 460.

Uses IDEA-Research/grounding-dino-base (publicly available pretrained weights,
trained on Objects365/GoldG/Cap4M — NO Snapshot Serengeti data).
Saves top-5 bounding boxes and scores per image for train (6000) and test (1800)
with the bottom 18px camera timestamp strip cropped out.
"""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

STRIP_PX = 18
MODEL_ID = "IDEA-Research/grounding-dino-base"
TEXT_PROMPT = "animal. antelope. gazelle. deer. wildebeest. mammal."
BATCH_SIZE = 16
TOP_K = 5


def find_data_root():
    inp = Path("/kaggle/input")
    for cand in [inp / "competitions" / "seng-460", inp / "seng-460"]:
        if cand.is_dir():
            comp = cand
            break
    else:
        found = list(inp.rglob("train.csv"))
        assert found, f"Could not find train.csv under {inp}"
        comp = found[0].parent
    print(f"Using competition root: {comp}")
    for p in sorted(comp.iterdir()):
        print(" ", p.name, "(dir)" if p.is_dir() else f"({p.stat().st_size} bytes)")
    return comp


def resolve_img_dir(comp: Path, split: str) -> Path:
    # Handle both train/<id>.jpg and train/train/<id>.jpg
    d1 = comp / split
    d2 = comp / split / split
    if d2.is_dir() and any(d2.glob("*.jpg")):
        return d2
    return d1


def run_split(model, processor, device, ids, img_dir: Path, split_name: str):
    n = len(ids)
    boxes_out = np.zeros((n, TOP_K, 4), dtype=np.float32)  # normalized [x1, y1, x2, y2] in strip-cropped image
    scores_out = np.zeros((n, TOP_K), dtype=np.float32)

    t0 = time.time()
    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        batch_ids = ids[start:end]
        imgs = []
        sizes = []
        for img_id in batch_ids:
            im = Image.open(img_dir / f"{img_id}.jpg").convert("RGB")
            w, h = im.size
            im = im.crop((0, 0, w, h - STRIP_PX))
            imgs.append(im)
            sizes.append((h - STRIP_PX, w))  # (H, W)

        inputs = processor(
            images=imgs,
            text=[TEXT_PROMPT] * len(imgs),
            return_tensors="pt",
            padding=True,
        ).to(device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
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
            # Normalize to [0, 1]
            bx[:, [0, 2]] = np.clip(bx[:, [0, 2]] / w, 0.0, 1.0)
            bx[:, [1, 3]] = np.clip(bx[:, [1, 3]] / h, 0.0, 1.0)
            k = len(sc)
            scores_out[start + i, :k] = sc
            boxes_out[start + i, :k] = bx

        if (start // BATCH_SIZE) % 25 == 0 or end == n:
            elapsed = time.time() - t0
            rate = end / max(elapsed, 1e-6)
            print(f"[{split_name}] {end}/{n} ({rate:.1f} img/s, elapsed {elapsed:.1f}s)", flush=True)

    return boxes_out, scores_out


def main():
    print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    comp = find_data_root()

    train_dir = resolve_img_dir(comp, "train")
    test_dir = resolve_img_dir(comp, "test")
    train_ids = sorted(p.stem for p in train_dir.glob("*.jpg"))
    test_ids = pd.read_csv(comp / "sample_submission.csv")["id"].tolist()
    print(f"train_dir={train_dir} ({len(train_ids)}), test_dir={test_dir} ({len(test_ids)})", flush=True)

    print(f"Loading {MODEL_ID}...", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(device).eval()

    tr_boxes, tr_scores = run_split(model, processor, device, train_ids, train_dir, "train")
    te_boxes, te_scores = run_split(model, processor, device, test_ids, test_dir, "test")

    out_dir = Path("/kaggle/working")
    np.savez_compressed(
        out_dir / "gdino_detections.npz",
        train_ids=np.array(train_ids),
        train_boxes=tr_boxes,
        train_scores=tr_scores,
        test_ids=np.array(test_ids),
        test_boxes=te_boxes,
        test_scores=te_scores,
    )
    print("Saved /kaggle/working/gdino_detections.npz", flush=True)
    print(f"Train max_score quantiles: {np.quantile(tr_scores[:, 0], [0.1, 0.2, 0.5, 0.8, 0.9]).round(3)}")
    print(f"Test  max_score quantiles: {np.quantile(te_scores[:, 0], [0.1, 0.2, 0.5, 0.8, 0.9]).round(3)}")


if __name__ == "__main__":
    main()
