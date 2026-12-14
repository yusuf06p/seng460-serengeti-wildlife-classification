"""Extract frozen HFlip-TTA embeddings from 4 diverse SOTA backbones on SENG 460 full images (strip-cropped).

Models (all public pretrained weights, no Snapshot Serengeti data):
1. DINOv2-Giant-Reg4 (vit_giant_patch14_reg4_dinov2.lvd142m, 364x504, cls+patch_mean)
2. SigLIP-SO400M-384 (google/siglip2-so400m-patch14-384 or fallback google/siglip-so400m-patch14-384)
3. EVA-02-Large-448 (eva02_large_patch14_448.mim_m38m_ft_in22k_in1k)
4. ConvNeXt-Large-384 (convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384)
"""
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from transformers import AutoImageProcessor, AutoModel

STRIP_PX = 18
OUT_DIR = Path("/kaggle/working")


def resolve_img_dir(comp: Path, split: str) -> Path:
    d2 = comp / split / split
    if d2.is_dir() and any(d2.glob("*.jpg")):
        return d2
    return comp / split


class StripCroppedDS(Dataset):
    def __init__(self, ids, img_dir: Path, tfm):
        self.ids = ids
        self.img_dir = img_dir
        self.tfm = tfm

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        im = Image.open(self.img_dir / f"{self.ids[idx]}.jpg").convert("RGB")
        w, h = im.size
        im = im.crop((0, 0, w, h - STRIP_PX))
        return self.tfm(im)


@torch.no_grad()
def extract_timm_model(name, model_id, img_size, train_ids, train_dir, test_ids, test_dir, batch_size=32, cls_and_mean=False):
    t0 = time.time()
    print(f"\n=== Extracting {name} ({model_id}, size={img_size}) ===", flush=True)
    device = torch.device("cuda")
    kwargs = dict(pretrained=True, num_classes=0)
    if "dinov2" in model_id:
        kwargs["dynamic_img_size"] = True
    model = timm.create_model(model_id, **kwargs).to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg["mean"], cfg["std"]

    if isinstance(img_size, int):
        resize_arg = (img_size, img_size)
    else:
        resize_arg = img_size  # (H, W)
    tfm = T.Compose([
        T.Resize(resize_arg, interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])

    def run_loader(ids, img_dir):
        ds = StripCroppedDS(ids, img_dir, tfm)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
        outs = []
        for x in dl:
            x = x.to(device, non_blocking=True)
            xf = torch.flip(x, dims=[-1])
            with torch.amp.autocast("cuda", dtype=torch.float16):
                if cls_and_mean:
                    f1 = model.forward_features(x)
                    f2 = model.forward_features(xf)
                    n_prefix = getattr(model, "num_prefix_tokens", 1)
                    e1 = torch.cat([f1[:, 0], f1[:, n_prefix:].mean(dim=1)], dim=-1)
                    e2 = torch.cat([f2[:, 0], f2[:, n_prefix:].mean(dim=1)], dim=-1)
                else:
                    e1 = model(x)
                    e2 = model(xf)
                e = 0.5 * (e1.float() + e2.float())
            outs.append(e.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)

    tr = run_loader(train_ids, train_dir)
    te = run_loader(test_ids, test_dir)
    np.save(OUT_DIR / f"{name}_train.npy", tr)
    np.save(OUT_DIR / f"{name}_test.npy", te)
    print(f"Saved {name}: train={tr.shape}, test={te.shape} in {time.time()-t0:.1f}s", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def extract_siglip(train_ids, train_dir, test_ids, test_dir, batch_size=32):
    t0 = time.time()
    device = torch.device("cuda")
    model_id = None
    for cand in ["google/siglip2-so400m-patch14-384", "google/siglip-so400m-patch14-384"]:
        try:
            print(f"\n=== Trying {cand} ===", flush=True)
            proc = AutoImageProcessor.from_pretrained(cand)
            full_model = AutoModel.from_pretrained(cand, torch_dtype=torch.float16).to(device).eval()
            model_id = cand
            break
        except Exception as e:
            print(f"Failed {cand}: {e}", flush=True)
    assert model_id is not None

    name = "siglip2_so400m_384" if "siglip2" in model_id else "siglip_so400m_384"
    mean = proc.image_mean
    std = proc.image_std
    tfm = T.Compose([
        T.Resize((384, 384), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])

    def run_loader(ids, img_dir):
        ds = StripCroppedDS(ids, img_dir, tfm)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
        outs = []
        for x in dl:
            x = x.to(device, non_blocking=True)
            xf = torch.flip(x, dims=[-1])
            with torch.amp.autocast("cuda", dtype=torch.float16):
                e1 = full_model.get_image_features(pixel_values=x)
                e2 = full_model.get_image_features(pixel_values=xf)
                if not isinstance(e1, torch.Tensor):
                    e1 = e1.pooler_output
                    e2 = e2.pooler_output
                e = 0.5 * (e1.float() + e2.float())
            outs.append(e.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)

    tr = run_loader(train_ids, train_dir)
    te = run_loader(test_ids, test_dir)
    np.save(OUT_DIR / f"{name}_train.npy", tr)
    np.save(OUT_DIR / f"{name}_test.npy", te)
    print(f"Saved {name}: train={tr.shape}, test={te.shape} in {time.time()-t0:.1f}s", flush=True)
    del full_model
    gc.collect()
    torch.cuda.empty_cache()


def find_data_root() -> Path:
    inp = Path("/kaggle/input")
    for cand in [inp / "competitions" / "seng-460", inp / "seng-460"]:
        if cand.is_dir():
            return cand
    found = list(inp.rglob("train.csv"))
    assert found, f"Could not find train.csv under {inp}"
    return found[0].parent


def main():
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    comp = find_data_root()
    print("Using comp root:", comp, flush=True)
    train_dir = resolve_img_dir(comp, "train")
    test_dir = resolve_img_dir(comp, "test")
    train_ids = sorted(p.stem for p in train_dir.glob("*.jpg"))
    test_ids = pd.read_csv(comp / "sample_submission.csv")["id"].tolist()
    print(f"Found {len(train_ids)} train images, {len(test_ids)} test images", flush=True)
    np.save(OUT_DIR / "train_ids.npy", np.array(train_ids))
    np.save(OUT_DIR / "test_ids.npy", np.array(test_ids))

    # 1. SigLIP(2)-SO400M-384
    extract_siglip(train_ids, train_dir, test_ids, test_dir, batch_size=32)

    # 2. EVA-02-Large-448
    extract_timm_model(
        "eva02_l_448",
        "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
        448,
        train_ids, train_dir, test_ids, test_dir,
        batch_size=32,
        cls_and_mean=False,
    )

    # 3. ConvNeXt-Large-384
    extract_timm_model(
        "convnext_l_384",
        "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384",
        384,
        train_ids, train_dir, test_ids, test_dir,
        batch_size=32,
        cls_and_mean=False,
    )

    # 4. DINOv2-Giant-Reg4 (364x504 preserves 270x384 aspect ratio, multiple of 14)
    extract_timm_model(
        "dinov2_g_reg4_504",
        "vit_giant_patch14_reg4_dinov2.lvd142m",
        (364, 504),
        train_ids, train_dir, test_ids, test_dir,
        batch_size=16,
        cls_and_mean=True,
    )

    print("\nALL DONE! Files in /kaggle/working:", sorted(p.name for p in OUT_DIR.glob("*.npy")))


if __name__ == "__main__":
    main()
