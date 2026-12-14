"""Extract frozen backbone embeddings for train and test (with h-flip TTA).

Usage:
    uv run python src/features.py --model clip_l336
    uv run python src/features.py --model dinov2_l
    uv run python src/features.py --model bioclip2
    uv run python src/features.py --model dinov2_l672   # or dinov2_l896
Saves features/<model>_<split>.npy (rows aligned with load_split order).

bioclip2 (BioCLIP 2, ViT-L/14 at 224, MIT licence) crops the info strip and embeds four
views: the whole frame and three overlapping square crops, so small animals get more
pixels. It saves bioclip2_<split>.npy (whole frame), bioclip2crops_<split>.npy (mean of
the crops) and zs_bioclip2_<split>.npy (zero-shot class probabilities from species-name
prompts, i.e. no training on this competition's cameras at all).

dinov2_l672 / dinov2_l896 run DINOv2-L on the strip-cropped frame upscaled to 476x672 /
630x896 (patch 14, aspect kept) so small animals span more patches. They save
<model>_<split>.npy (CLS + mean patch token, like dinov2_l) and <model>max_<split>.npy
(per-channel max over patch tokens, which keeps a small animal's signal from being
averaged away by the background).
"""
import argparse

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm

from common import CLASSES, FEATURES, STRIP_PX, load_split

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def build(model_name: str):
    """Return (model, transform, forward_fn). Images are resized without cropping
    so animals near the frame edges are kept."""
    if model_name == "clip_l336":
        import open_clip

        model, _, _ = open_clip.create_model_and_transforms("ViT-L-14-336", pretrained="openai")
        tf = T.Compose([T.Resize((336, 336), interpolation=T.InterpolationMode.BICUBIC),
                        T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])

        def fwd(x):
            return model.encode_image(x)

    elif model_name == "dinov2_l":
        import timm

        model = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True,
                                  num_classes=0, dynamic_img_size=True)
        # 448x336 keeps the 4:3 aspect ratio and is a multiple of the 14px patch.
        tf = T.Compose([T.Resize((336, 448), interpolation=T.InterpolationMode.BICUBIC),
                        T.ToTensor(), T.Normalize(IMNET_MEAN, IMNET_STD)])

        def fwd(x):
            tokens = model.forward_features(x)  # (B, 1 + N, C)
            cls = tokens[:, 0]
            patch_mean = tokens[:, model.num_prefix_tokens:].mean(1)
            return torch.cat([cls, patch_mean], dim=1)

    else:
        raise ValueError(model_name)
    return model, tf, fwd


class ImageDS(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def extract(model_name: str, batch_size: int):
    model, tf, fwd = build(model_name)
    model = model.cuda().eval()
    FEATURES.mkdir(exist_ok=True)
    for split in ("train", "test"):
        df = load_split(split)
        dl = DataLoader(ImageDS(df["path"].tolist(), tf), batch_size=batch_size,
                        num_workers=4, pin_memory=True)
        out = []
        for x in tqdm(dl, desc=f"{model_name}/{split}"):
            x = x.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                f = (fwd(x).float() + fwd(torch.flip(x, dims=[3])).float()) / 2
            out.append(f.cpu().numpy())
        feats = np.concatenate(out).astype(np.float32)
        np.save(FEATURES / f"{model_name}_{split}.npy", feats)
        print(split, feats.shape)


BIOCLIP2_PROMPTS = {
    "empty": "a camera trap photo of empty savanna grassland with no animals",
    "gazellegrants": "a camera trap photo of Nanger granti, Grant's gazelle",
    "gazellethomsons": "a camera trap photo of Eudorcas thomsonii, Thomson's gazelle",
    "hartebeest": "a camera trap photo of Alcelaphus buselaphus, hartebeest",
    "impala": "a camera trap photo of Aepyceros melampus, impala",
    "wildebeest": "a camera trap photo of Connochaetes taurinus, blue wildebeest",
}


class MultiViewDS(Dataset):
    """Whole frame + left / centre / right square crops, info strip removed."""

    def __init__(self, paths, size):
        self.paths, self.size = paths, size
        self.norm = T.Compose([T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        w, h = im.size
        h -= STRIP_PX
        im = im.crop((0, 0, w, h))
        views = [im] + [im.crop((x, 0, x + h, h)) for x in (0, (w - h) // 2, w - h)]
        return torch.stack([self.norm(v.resize((self.size, self.size), Image.BICUBIC)) for v in views])


class StripCroppedDS(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        w, h = im.size
        return self.tf(im.crop((0, 0, w, h - STRIP_PX)))


DINO_HR = {"dinov2_l672": (476, 672), "dinov2_l896": (630, 896)}


@torch.no_grad()
def extract_dinov2_hr(name: str, batch_size: int):
    import timm

    size = DINO_HR[name]
    model = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True,
                              num_classes=0, dynamic_img_size=True).cuda().eval()
    tf = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(IMNET_MEAN, IMNET_STD)])

    def fwd(x):
        tokens = model.forward_features(x)
        patches = tokens[:, model.num_prefix_tokens:]
        return torch.cat([tokens[:, 0], patches.mean(1), patches.amax(1)], dim=1)

    FEATURES.mkdir(exist_ok=True)
    for split in ("train", "test"):
        df = load_split(split)
        dl = DataLoader(StripCroppedDS(df["path"].tolist(), tf), batch_size=batch_size,
                        num_workers=4, pin_memory=True)
        out = []
        for x in tqdm(dl, desc=f"{name}/{split}"):
            x = x.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                f = (fwd(x).float() + fwd(torch.flip(x, dims=[3])).float()) / 2
            out.append(f.cpu().numpy())
        f = np.concatenate(out).astype(np.float32)
        d = f.shape[1] // 3
        np.save(FEATURES / f"{name}_{split}.npy", f[:, : 2 * d])
        np.save(FEATURES / f"{name}max_{split}.npy", f[:, 2 * d:])
        print(name, split, f.shape)


@torch.no_grad()
def extract_bioclip2(batch_size: int):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
    tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip-2")
    model = model.cuda().eval()
    with torch.autocast("cuda", dtype=torch.float16):
        text = model.encode_text(tokenizer([BIOCLIP2_PROMPTS[c] for c in CLASSES]).cuda()).float()
    text = text / text.norm(dim=1, keepdim=True)
    scale = model.logit_scale.exp().float()
    FEATURES.mkdir(exist_ok=True)
    for split in ("train", "test"):
        df = load_split(split)
        dl = DataLoader(MultiViewDS(df["path"].tolist(), 224), batch_size=batch_size,
                        num_workers=4, pin_memory=True)
        full, crops, zs = [], [], []
        for x in tqdm(dl, desc=f"bioclip2/{split}"):
            b, v = x.shape[:2]
            x = x.cuda(non_blocking=True).flatten(0, 1)
            with torch.autocast("cuda", dtype=torch.float16):
                f = (model.encode_image(x).float() + model.encode_image(torch.flip(x, dims=[3])).float()) / 2
            f = f.view(b, v, -1)
            full.append(f[:, 0].cpu().numpy())
            crops.append(f[:, 1:].mean(1).cpu().numpy())
            fn = f / f.norm(dim=2, keepdim=True)
            zs.append((scale * fn @ text.T).softmax(-1).mean(1).cpu().numpy())
        for name, arr in (("bioclip2", full), ("bioclip2crops", crops), ("zs_bioclip2", zs)):
            arr = np.concatenate(arr).astype(np.float32)
            np.save(FEATURES / f"{name}_{split}.npy", arr)
            print(name, split, arr.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["clip_l336", "dinov2_l", "bioclip2", *DINO_HR])
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    if args.model == "bioclip2":
        extract_bioclip2(args.batch_size)
    elif args.model in DINO_HR:
        extract_dinov2_hr(args.model, args.batch_size)
    else:
        extract(args.model, args.batch_size)
