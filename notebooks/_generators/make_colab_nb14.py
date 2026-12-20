"""Notebook 14 (Colab): Final DINOv2 Suite (Donuk DINOv2-Giant-Reg4 Probe + 5-Fold Native DINOv2-Large-Reg4 FT)
ve 4 Adaylı Final Ensemble Üreticisi.

Kullanım:
  python3 notebooks/_generators/make_colab_nb14.py notebooks/14_final_dinov2_suite_colab.ipynb
"""
import json
import sys

out_path = sys.argv[1] if len(sys.argv) > 1 else "notebooks/14_final_dinov2_suite_colab.ipynb"

# ---------------------------------------------------------------------------
# Stage 2 Eğitim Scripti: /content/train_nb14.py
# (make_colab_nb12.py mimarisi üzerine DINOv2-Large-Reg4 + 3-View TTA + Kilitli exp13 Foldları)
# ---------------------------------------------------------------------------
TRAIN_NB14_PY = r'''import os, glob, time, json, math, random, argparse, shutil
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import timm

CFG = dict(
    exp_name           = 'exp16_dinov2l_reg4_ft',
    model_name         = 'vit_large_patch14_reg4_dinov2.lvd142m',
    img_h              = 294,
    img_w              = 392,
    n_folds            = 5,
    epochs             = 9,
    batch_size         = 16,
    grad_accum         = 2,
    lr                 = 3.5e-5,
    head_lr            = 1.5e-4,
    head_warmup_epochs = 1,
    head_warmup_lr     = 1e-3,
    llrd               = 0.90,
    min_lr_ratio       = 0.05,
    weight_decay       = 0.05,
    warmup_epochs      = 1,
    label_smoothing    = 0.1,
    drop_path_rate     = 0.25,
    grad_clip          = 1.0,
    grad_checkpoint    = 'auto',
    crop_scale_min     = 0.60,
    color_strength     = 1.0,
    gray_p             = 0.06,
    crop_csv           = '',
    trim_banner_px     = 14,
    p_crop_train       = 0.72,
    p_tight_in_crop    = 0.6944,   # 0.50 / 0.72 -> %50 tight crop, %22 wide crop, %28 full
    wide_scale         = 1.25,
    dual_crop_w        = 0.72,
    tta_tight_w        = 0.60,     # final TTA'da 0.60 tight + 0.40 wide
    use_soup           = True,
    fold_mode          = 'locked_exp13',
    seed               = 2026,
    tta                = True,
    save_weights       = False,
    resume             = True,
)
CFG.update(json.loads(os.environ.get('CFG_JSON', '{}')))

TRAIN_CSV        = os.environ.get('TRAIN_CSV', '/content/data/train.csv')
TRAIN_DIR        = os.environ.get('TRAIN_DIR', '/content/data/train/train')
TEST_DIR         = os.environ.get('TEST_DIR', '/content/data/test/test')
LOCKED_FOLDS_CSV = os.environ.get('LOCKED_FOLDS_CSV', '/content/folds_exp13_locked.csv')
OUT_DIR          = os.environ.get('OUT_DIR', '/content/exp16_dinov2l_reg4_ft')
FOLD_DIR         = f'{OUT_DIR}/folds'
DEVICE           = 'cuda'
AMP_DTYPE        = torch.float16
MEM_FMT          = torch.contiguous_format


def seed_everything(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def _atomic_csv(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.{os.getpid()}.tmp'
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def resolve_model_name(name):
    if name.startswith('hf-hub:'):
        return name
    base = name.split('/')[-1]
    avail = set(timm.list_pretrained('*dinov2*') or [])
    if not avail:
        avail = set(timm.list_pretrained(base.split('.')[0] + '*') or [])
    return base if base in avail else f'hf-hub:timm/{base}'


def cfg_signature():
    keys = [
        'model_name', 'img_h', 'img_w', 'epochs', 'lr', 'head_lr',
        'llrd', 'dual_crop_w', 'fold_mode', 'seed', 'crop_csv', 'wide_scale',
    ]
    return {k: CFG[k] for k in keys}


def load_meta(debug=False):
    train_df = pd.read_csv(TRAIN_CSV)
    classes = sorted(train_df['label'].unique())
    train_df['y'] = train_df['label'].map({c: i for i, c in enumerate(classes)})
    train_df['path'] = TRAIN_DIR + '/' + train_df['id'] + '.jpg'

    ss_env = os.environ.get('SAMPLE_SUB', '')
    ss_files = [p for p in [ss_env] if p and os.path.exists(p)]
    test_files = {f[:-4] for f in os.listdir(TEST_DIR) if f.endswith('.jpg')}
    if ss_files and set(pd.read_csv(ss_files[0])['id']) == test_files:
        test_df = pd.read_csv(ss_files[0])[['id']].copy()
    else:
        test_df = pd.DataFrame({'id': sorted(test_files)})
    test_df['path'] = TEST_DIR + '/' + test_df['id'] + '.jpg'

    if debug:
        train_df = train_df.groupby('label').sample(60, random_state=0).reset_index(drop=True)
        test_df = test_df.iloc[:100].reset_index(drop=True)
        skf = StratifiedKFold(n_splits=CFG['n_folds'], shuffle=True, random_state=CFG['seed'])
        train_df['fold'] = -1
        for f, (_, va) in enumerate(skf.split(train_df, train_df['y'])):
            train_df.loc[va, 'fold'] = f
        return train_df, test_df, classes

    assert os.path.exists(LOCKED_FOLDS_CSV), f'Kilitli fold dosyası bulunamadı: {LOCKED_FOLDS_CSV}'
    lf = pd.read_csv(LOCKED_FOLDS_CSV).set_index('id')
    assert len(lf) == len(train_df) and set(lf.index) == set(train_df['id']), 'Kilitli fold ID eşleşmesi hatalı!'
    train_df['fold'] = lf.loc[train_df['id'], 'fold'].values.astype(np.int32)
    assert set(train_df['fold'].unique()) == set(range(CFG['n_folds'])), 'Fold indeksleri eksik!'
    return train_df, test_df, classes


def load_crop_boxes(ids):
    if not CFG['crop_csv']:
        return [None] * len(ids)
    cb = pd.read_csv(CFG['crop_csv']).set_index('id')
    missing = [i for i in ids if i not in cb.index]
    assert not missing, f'crop_csv içinde olmayan id: {len(missing)} (ör. {missing[:3]})'
    cb = cb.loc[list(ids)]
    return [tuple(r) if h else None for h, r in zip(cb['has_crop'].values, cb[['x0', 'y0', 'x1', 'y1']].values)]


def load_tri_images(paths, boxes=None):
    """RAM'e full (14px şerit kesik), tight crop ve wide (1.25x) crop görsellerini yükler."""
    H, W = int(CFG['img_h']), int(CFG['img_w'])
    trim_px = int(CFG.get('trim_banner_px', 14))
    w_scale = float(CFG.get('wide_scale', 1.25))
    paths = list(paths)
    boxes = list(boxes) if boxes is not None else [None] * len(paths)

    def load_full(p):
        im = Image.open(p).convert('RGB')
        ow, oh = im.size
        if trim_px > 0 and oh > trim_px + 64:
            im = im.crop((0, 0, ow, oh - trim_px))
        if im.size != (W, H):
            im = im.resize((W, H), Image.BICUBIC)
        return np.asarray(im, dtype=np.uint8)

    def load_crop_pair(a):
        p, bx = a
        im = Image.open(p).convert('RGB')
        ow, oh = im.size
        x0, y0, x1, y1 = bx[0] * ow, bx[1] * oh, bx[2] * ow, bx[3] * oh

        # Tight crop
        ty1 = min(y1, oh - trim_px) if (trim_px > 0 and oh > trim_px + 64 and (min(y1, oh - trim_px) - y0) >= 48) else y1
        im_t = im.crop((x0, y0, x1, ty1)).resize((W, H), Image.BICUBIC)

        # Wide crop (merkez etrafında w_scale katı, kare sınırları içinde)
        bw, bh = max(8.0, x1 - x0), max(8.0, y1 - y0)
        s = min(w_scale, ow / bw, oh / bh)
        nw, nh = bw * s, bh * s
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        wx0 = min(max(cx - nw / 2.0, 0.0), ow - nw)
        wy0 = min(max(cy - nh / 2.0, 0.0), oh - nh)
        wx1, wy1 = wx0 + nw, wy0 + nh
        if trim_px > 0 and oh > trim_px + 64 and (min(wy1, oh - trim_px) - wy0) >= 48:
            wy1 = min(wy1, oh - trim_px)
        im_w = im.crop((wx0, wy0, wx1, wy1)).resize((W, H), Image.BICUBIC)

        return np.asarray(im_t, dtype=np.uint8), np.asarray(im_w, dtype=np.uint8)

    with ThreadPoolExecutor(8) as ex:
        full_imgs = np.stack(list(ex.map(load_full, paths)))

    crop_pos = np.full(len(paths), -1, dtype=np.int32)
    crop_jobs = []
    for i, (p, bx) in enumerate(zip(paths, boxes)):
        if bx is not None:
            crop_pos[i] = len(crop_jobs)
            crop_jobs.append((p, bx))

    if crop_jobs:
        with ThreadPoolExecutor(8) as ex:
            pairs = list(ex.map(load_crop_pair, crop_jobs))
        crop_imgs = np.stack([p[0] for p in pairs])
        wide_imgs = np.stack([p[1] for p in pairs])
    else:
        crop_imgs = np.empty((0, H, W, 3), dtype=np.uint8)
        wide_imgs = np.empty((0, H, W, 3), dtype=np.uint8)
    return full_imgs, crop_imgs, wide_imgs, crop_pos


def _to_gpu_tensor(arr):
    x = torch.from_numpy(arr).to(DEVICE, non_blocking=True)
    return x.permute(0, 3, 1, 2).float().contiguous(memory_format=MEM_FMT)


def get_batch(imgs, idx):
    return _to_gpu_tensor(imgs[idx])


def get_train_batch(full_imgs, crop_imgs, wide_imgs, crop_pos, b_idx, rng):
    arr = full_imgs[b_idx].copy()
    cp = crop_pos[b_idx]
    has_c = cp >= 0
    p_c = float(CFG.get('p_crop_train', 0.72))
    p_tight = p_c * float(CFG.get('p_tight_in_crop', 0.6944))
    if has_c.any() and len(crop_imgs) > 0 and p_c > 0:
        u = rng.random(len(b_idx))
        use_tight = has_c & (u < p_tight)
        use_wide = has_c & (u >= p_tight) & (u < p_c)
        if use_tight.any():
            arr[use_tight] = crop_imgs[cp[use_tight]]
        if use_wide.any():
            arr[use_wide] = wide_imgs[cp[use_wide]]
    return _to_gpu_tensor(arr)


def gpu_augment(x):
    B = x.shape[0]
    dev = x.device
    area = torch.empty(B, device=dev).uniform_(CFG['crop_scale_min'], 1.0)
    ratio = torch.exp(torch.empty(B, device=dev).uniform_(math.log(0.87), math.log(1.15)))
    sx = torch.sqrt(area * ratio).clamp(max=1.0)
    sy = torch.sqrt(area / ratio).clamp(max=1.0)
    tx = (torch.rand(B, device=dev) * 2 - 1) * (1 - sx)
    ty = (torch.rand(B, device=dev) * 2 - 1) * (1 - sy)
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = sx * flip
    theta[:, 0, 2] = tx
    theta[:, 1, 1] = sy
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)
    k = CFG['color_strength']
    b = torch.empty(B, 1, 1, 1, device=dev).uniform_(1 - 0.25 * k, 1 + 0.25 * k)
    c = torch.empty(B, 1, 1, 1, device=dev).uniform_(1 - 0.25 * k, 1 + 0.25 * k)
    s = torch.empty(B, 1, 1, 1, device=dev).uniform_(max(0.0, 1 - 0.2 * k), 1 + 0.2 * k)
    x = x * b
    gm = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).mean((2, 3), keepdim=True)
    x = (x - gm) * c + gm
    g = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    x = (x - g) * s + g
    if CFG['gray_p'] > 0:
        gm2 = torch.rand(B, 1, 1, 1, device=dev) < CFG['gray_p']
        g2 = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        x = torch.where(gm2, g2.expand_as(x), x)
    return x.clamp(0, 255).contiguous(memory_format=MEM_FMT)


class DinoClsPatchWrapper(nn.Module):
    """DINOv2-Reg4 omurgasından CLS + mean(patch_tokens) birleştirip sınıflandırır."""

    def __init__(self, backbone_name, num_classes, img_h, img_w, drop_path_rate=0.25, pretrained=True):
        super().__init__()
        mn = resolve_model_name(backbone_name)
        self.backbone = timm.create_model(
            mn,
            pretrained=pretrained,
            num_classes=0,
            dynamic_img_size=True,
            img_size=(img_h, img_w),
            drop_path_rate=drop_path_rate,
        )
        self.npref = int(getattr(self.backbone, 'num_prefix_tokens', 5))
        dim = int(self.backbone.num_features)
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Dropout(0.20),
            nn.Linear(dim * 2, num_classes),
        )

    def get_classifier(self):
        return self.head

    def set_grad_checkpointing(self, enable=True):
        if hasattr(self.backbone, 'set_grad_checkpointing'):
            self.backbone.set_grad_checkpointing(enable)

    def forward(self, x):
        f = self.backbone.forward_features(x)
        feat = torch.cat([f[:, 0], f[:, self.npref:].mean(dim=1)], dim=-1)
        return self.head(feat)


def build_model(num_classes, pretrained=True):
    m = DinoClsPatchWrapper(
        CFG['model_name'], num_classes, int(CFG['img_h']), int(CFG['img_w']),
        drop_path_rate=CFG['drop_path_rate'], pretrained=pretrained,
    )
    gc_cfg = CFG.get('grad_checkpoint', 'auto')
    use_gc = (torch.cuda.get_device_properties(0).total_memory < 20 * (1024 ** 3)) if gc_cfg == 'auto' else bool(gc_cfg)
    if use_gc:
        m.set_grad_checkpointing(True)
    return m.to(DEVICE).to(memory_format=MEM_FMT)


def get_head_param_ids(model):
    cls_mod = model.get_classifier()
    ids = {id(p) for p in cls_mod.parameters()}
    assert len(ids) >= 2, 'Sınıflandırıcı parametreleri bulunamadı!'
    return ids


def build_llrd_optimizer(model):
    head_ids = get_head_param_ids(model)
    n_blocks = len(model.backbone.blocks)
    groups = {}
    block_ids_seen = set()

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = (p.ndim <= 1) or name.endswith('.bias') or any(
            k in name for k in ('pos_embed', 'cls_token', 'reg_token', 'rope', 'gamma')
        )
        wd = 0.0 if no_wd else float(CFG['weight_decay'])

        if id(p) in head_ids:
            lr = float(CFG['head_lr'])
        else:
            clean = name[len('backbone.'):] if name.startswith('backbone.') else name
            if clean.startswith('blocks.'):
                b_idx = int(clean.split('.')[1])
                block_ids_seen.add(b_idx)
                layer_id = b_idx + 1
            elif clean.startswith(('patch_embed', 'cls_token', 'pos_embed', 'reg_token', 'norm_pre')):
                layer_id = 0
            else:
                layer_id = n_blocks + 1
            lr = float(CFG['lr']) * (float(CFG['llrd']) ** (n_blocks + 1 - layer_id))

        key = (round(lr, 10), wd)
        if key not in groups:
            groups[key] = {'params': [], 'lr': lr, 'weight_decay': wd}
        groups[key]['params'].append(p)

    assert len(block_ids_seen) == n_blocks, f'LLRD blok sayısı uyumsuz: {len(block_ids_seen)} != {n_blocks}'
    return torch.optim.AdamW(list(groups.values()))


@torch.no_grad()
def predict(model, imgs, idx, norm, tta=False):
    model.eval()
    out, bs, idx = [], max(8, CFG['batch_size'] * 2), np.asarray(idx)
    for i in range(0, len(idx), bs):
        x = norm(get_batch(imgs, idx[i:i + bs]))
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            p = model(x).float().softmax(1)
            if tta:
                p = (p + model(torch.flip(x, dims=[3])).float().softmax(1)) / 2
        out.append(p.cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def predict_dual(model, full_imgs, crop_imgs, crop_pos, idx, norm, tta=False):
    idx = np.asarray(idx)
    p_full = predict(model, full_imgs, idx, norm, tta=tta)
    p_crop = p_full.copy()
    cp = crop_pos[idx]
    sub = cp >= 0
    if sub.any() and len(crop_imgs) > 0:
        p_crop[sub] = predict(model, crop_imgs, cp[sub], norm, tta=tta)
    w = float(CFG.get('dual_crop_w', 0.72))
    p_dual = w * p_crop + (1.0 - w) * p_full
    return p_dual, p_crop, p_full


@torch.no_grad()
def predict_tri(model, full_imgs, crop_imgs, wide_imgs, crop_pos, idx, norm, tta=True):
    idx = np.asarray(idx)
    p_full = predict(model, full_imgs, idx, norm, tta=tta)
    p_crop = p_full.copy()
    cp = crop_pos[idx]
    sub = cp >= 0
    if sub.any() and len(crop_imgs) > 0:
        p_tight = predict(model, crop_imgs, cp[sub], norm, tta=tta)
        p_wide = predict(model, wide_imgs, cp[sub], norm, tta=tta)
        tw = float(CFG.get('tta_tight_w', 0.60))
        p_crop[sub] = tw * p_tight + (1.0 - tw) * p_wide
    w = float(CFG.get('dual_crop_w', 0.72))
    p_dual = w * p_crop + (1.0 - w) * p_full
    return p_dual, p_crop, p_full


def _run_epoch(ep, model, opt, sched, scaler, crit, tr_idx, y_all,
               full_imgs, crop_imgs, wide_imgs, crop_pos, norm, rng, tag, fold, phase_lbl):
    t0 = time.time()
    model.train()
    bs = int(CFG['batch_size'])
    ga = max(1, int(CFG.get('grad_accum', 1)))
    opt_spe = (len(tr_idx) // bs) // ga
    spe = opt_spe * ga
    tot_loss = torch.zeros((), device=DEVICE)
    perm = rng.permutation(tr_idx)
    opt.zero_grad(set_to_none=True)

    for step in range(spe):
        b_idx = perm[step * bs:(step + 1) * bs]
        x = norm(gpu_augment(get_train_batch(full_imgs, crop_imgs, wide_imgs, crop_pos, b_idx, rng)))
        y = torch.from_numpy(y_all[b_idx]).to(DEVICE)
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            loss = crit(model(x), y)
        tot_loss += loss.detach().float()
        scaler.scale(loss / ga).backward()

        if (step + 1) % ga == 0:
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], CFG['grad_clip'])
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if sched is not None:
                sched.step()

        if step == min(spe - 1, 59) and ep == 0:
            torch.cuda.synchronize()
            dt = max(1e-3, time.time() - t0)
            print(f'{tag} fold {fold} ({phase_lbl}) hız kontrolü: {step+1} micro-step {dt:.1f}s '
                  f'({(step+1)*bs/dt:.0f} img/s)', flush=True)

    return tot_loss.item() / max(1, spe), time.time() - t0, spe * bs


def train_fold(fold, train_df, tr_full, tr_crop, tr_wide, tr_cpos,
               te_full, te_crop, te_wide, te_cpos, classes, tag):
    seed_everything(CFG['seed'] + fold * 17)
    rng = np.random.default_rng(CFG['seed'] + fold * 17)
    y_all = train_df['y'].values
    tr_idx = np.where(train_df['fold'] != fold)[0]
    va_idx = np.where(train_df['fold'] == fold)[0]
    bs = int(CFG['batch_size'])
    ga = max(1, int(CFG.get('grad_accum', 1)))
    opt_spe = (len(tr_idx) // bs) // ga

    model = build_model(len(classes), pretrained=True)
    dcfg = timm.data.resolve_model_data_config(model.backbone)
    mean = torch.tensor(dcfg['mean'], device=DEVICE).view(1, 3, 1, 1) * 255.0
    std = torch.tensor(dcfg['std'], device=DEVICE).view(1, 3, 1, 1) * 255.0
    norm = lambda x: (x - mean) / std

    scaler = torch.amp.GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))
    crit = nn.CrossEntropyLoss(label_smoothing=CFG['label_smoothing'])
    best_f1, best_state, best_ep = -1.0, None, -1
    top_ft_ckpts = []

    hw_ep = min(int(CFG.get('head_warmup_epochs', 0)), int(CFG['epochs']))
    p2_ep = int(CFG['epochs']) - hw_ep

    if hw_ep > 0:
        head_ids = get_head_param_ids(model)
        for p in model.parameters():
            p.requires_grad = (id(p) in head_ids)
        head_params = [p for p in model.parameters() if p.requires_grad]
        if fold == 0:
            print(f'{tag} LP başlık: {len(head_params)} tensör ({sum(p.numel() for p in head_params):,} param)', flush=True)
        opt_hw = torch.optim.AdamW(head_params, lr=CFG['head_warmup_lr'], weight_decay=0.0)
        tot_hw = max(1, hw_ep * opt_spe)
        warm_hw = max(1, tot_hw // 5)
        sched_hw = torch.optim.lr_scheduler.LambdaLR(
            opt_hw,
            lambda s: (s + 1) / warm_hw if s < warm_hw else 0.5 * (1 + math.cos(math.pi * (s - warm_hw) / max(1, tot_hw - warm_hw))),
        )
        for ep in range(hw_ep):
            t_ep = time.time()
            loss_val, t_tr, n_img = _run_epoch(
                ep, model, opt_hw, sched_hw, scaler, crit,
                tr_idx, y_all, tr_full, tr_crop, tr_wide, tr_cpos, norm, rng, tag, fold, 'LP-head',
            )
            va_dual, va_crop, va_full = predict_dual(model, tr_full, tr_crop, tr_cpos, va_idx, norm, tta=False)
            f1 = f1_score(y_all[va_idx], va_dual.argmax(1), average='macro')
            f1_c = f1_score(y_all[va_idx], va_crop.argmax(1), average='macro')
            f1_f = f1_score(y_all[va_idx], va_full.argmax(1), average='macro')
            flag = ''
            if f1 > best_f1:
                best_f1, best_ep, flag = f1, ep, ' *'
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f'{tag} fold {fold} ep {ep+1:02d}/{CFG["epochs"]} [LP] | loss {loss_val:.4f} '
                  f'| val F1 dual:{f1:.4f} (crop:{f1_c:.4f} full:{f1_f:.4f}) '
                  f'| train {t_tr:.0f}s ({n_img/max(1e-3,t_tr):.0f} img/s) | top {time.time()-t_ep:.0f}s{flag}', flush=True)

    if p2_ep > 0:
        for p in model.parameters():
            p.requires_grad = True
        opt = build_llrd_optimizer(model)
        total = max(1, p2_ep * opt_spe)
        warm = min(total, max(1, int(CFG['warmup_epochs'] * opt_spe)))
        min_r = float(CFG.get('min_lr_ratio', 0.05))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: (0.1 + 0.9 * (s + 1) / warm) if s < warm else (
                min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
            ),
        )
        for ep2 in range(p2_ep):
            ep = hw_ep + ep2
            t_ep = time.time()
            loss_val, t_tr, n_img = _run_epoch(
                ep, model, opt, sched, scaler, crit,
                tr_idx, y_all, tr_full, tr_crop, tr_wide, tr_cpos, norm, rng, tag, fold, 'LLRD-FT',
            )
            va_dual, va_crop, va_full = predict_dual(model, tr_full, tr_crop, tr_cpos, va_idx, norm, tta=False)
            f1 = f1_score(y_all[va_idx], va_dual.argmax(1), average='macro')
            f1_c = f1_score(y_all[va_idx], va_crop.argmax(1), average='macro')
            f1_f = f1_score(y_all[va_idx], va_full.argmax(1), average='macro')
            flag = ''
            if f1 > best_f1:
                best_f1, best_ep, flag = f1, ep, ' *'
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if CFG.get('use_soup', True):
                if len(top_ft_ckpts) < 2 or f1 > top_ft_ckpts[-1][0]:
                    st_copy = best_state if (flag == ' *') else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    top_ft_ckpts.append((float(f1), int(ep), st_copy))
                    top_ft_ckpts.sort(key=lambda x: -x[0])
                    if len(top_ft_ckpts) > 2:
                        top_ft_ckpts.pop()

            print(f'{tag} fold {fold} ep {ep+1:02d}/{CFG["epochs"]} [FT] | loss {loss_val:.4f} '
                  f'| val F1 dual:{f1:.4f} (crop:{f1_c:.4f} full:{f1_f:.4f}) '
                  f'| train {t_tr:.0f}s ({n_img/max(1e-3,t_tr):.0f} img/s) | top {time.time()-t_ep:.0f}s{flag}', flush=True)

    used_soup = False
    if CFG.get('use_soup', True) and len(top_ft_ckpts) == 2 and (top_ft_ckpts[0][0] - top_ft_ckpts[1][0]) <= 0.010:
        f1_a, ep_a, st_a = top_ft_ckpts[0]
        f1_b, ep_b, st_b = top_ft_ckpts[1]
        soup_state = {
            k: (0.60 * st_a[k].float() + 0.40 * st_b[k].float()).to(st_a[k].dtype) if st_a[k].is_floating_point() else st_a[k]
            for k in st_a
        }
        model.load_state_dict(soup_state)
        va_s, _, _ = predict_dual(model, tr_full, tr_crop, tr_cpos, va_idx, norm, tta=False)
        f1_soup = float(f1_score(y_all[va_idx], va_s.argmax(1), average='macro'))
        if f1_soup >= f1_a - 0.0010:
            best_state = soup_state
            used_soup = True
            print(f'{tag} fold {fold} [Checkpoint Soup AKTİF] 0.60*ep{ep_a+1}({f1_a:.4f}) + 0.40*ep{ep_b+1}({f1_b:.4f}) -> val F1={f1_soup:.4f}', flush=True)
        else:
            print(f'{tag} fold {fold} [Checkpoint Soup atlandı] soup={f1_soup:.4f} < best1={f1_a:.4f}', flush=True)
    del top_ft_ckpts

    model.load_state_dict(best_state)
    oof_dual, oof_crop, oof_full = predict_tri(model, tr_full, tr_crop, tr_wide, tr_cpos, va_idx, norm, tta=CFG['tta'])
    tst_dual, tst_crop, tst_full = predict_tri(model, te_full, te_crop, te_wide, te_cpos, np.arange(len(te_full)), norm, tta=CFG['tta'])
    f1_tta = f1_score(y_all[va_idx], oof_dual.argmax(1), average='macro')
    f1_ctta = f1_score(y_all[va_idx], oof_crop.argmax(1), average='macro')
    f1_ftta = f1_score(y_all[va_idx], oof_full.argmax(1), average='macro')

    os.makedirs(FOLD_DIR, exist_ok=True)
    for tag_sfx, arr in [('', oof_dual), ('_crop', oof_crop), ('_full', oof_full)]:
        odf = pd.DataFrame(arr, columns=classes)
        odf.insert(0, 'id', train_df['id'].values[va_idx])
        odf.insert(1, 'label', train_df['label'].values[va_idx])
        odf.insert(2, 'fold', fold)
        _atomic_csv(odf, f'{FOLD_DIR}/fold{fold}_oof{tag_sfx}.csv')

    score_d = dict(
        fold=fold, f1=float(f1_tta), f1_crop=float(f1_ctta), f1_full=float(f1_ftta),
        best_epoch=best_ep + 1, used_soup=used_soup, n_val=int(len(va_idx)), cfg_sig=cfg_signature(),
    )
    return (tst_dual, tst_crop, tst_full), score_d, best_state


def merge_outputs(verbose=True):
    test_files = sorted(glob.glob(f'{FOLD_DIR}/fold[0-9]_test.csv'))
    if not test_files:
        if verbose:
            print('Henüz biten fold yok.')
        return None
    tests = [pd.read_csv(f) for f in test_files]
    assert all((t['id'].values == tests[0]['id'].values).all() for t in tests), 'Test id sırası foldlar arasında uyuşmuyor!'
    classes = [c for c in tests[0].columns if c != 'id']
    test_probs = np.mean([t[classes].values for t in tests], axis=0)
    sub = pd.DataFrame({'id': tests[0]['id'], 'label': np.array(classes)[test_probs.argmax(1)]})
    _atomic_csv(sub, f'{OUT_DIR}/submission.csv')
    _atomic_csv(pd.DataFrame(test_probs, columns=classes).assign(id=tests[0]['id']), f'{OUT_DIR}/test_probs.csv')

    oof = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{FOLD_DIR}/fold[0-9]_oof.csv'))], ignore_index=True)
    _atomic_csv(oof, f'{OUT_DIR}/oof_probs.csv')
    pred = np.array(classes)[oof[classes].values.argmax(1)]
    oof_f1 = float(f1_score(oof['label'], pred, average='macro'))

    extra_f1 = {}
    for sfx in ['_crop', '_full']:
        tf_s = sorted(glob.glob(f'{FOLD_DIR}/fold[0-9]_test{sfx}.csv'))
        of_s = sorted(glob.glob(f'{FOLD_DIR}/fold[0-9]_oof{sfx}.csv'))
        if len(tf_s) == len(test_files) and len(of_s) == len(test_files):
            tp_s = np.mean([pd.read_csv(f)[classes].values for f in tf_s], axis=0)
            _atomic_csv(pd.DataFrame(tp_s, columns=classes).assign(id=tests[0]['id']), f'{OUT_DIR}/test_probs{sfx}.csv')
            oo_s = pd.concat([pd.read_csv(f) for f in of_s], ignore_index=True)
            _atomic_csv(oo_s, f'{OUT_DIR}/oof_probs{sfx}.csv')
            pr_s = np.array(classes)[oo_s[classes].values.argmax(1)]
            extra_f1[f'oof_macro_f1{sfx}'] = float(f1_score(oo_s['label'], pr_s, average='macro'))

    scores = {
        'cfg': CFG, 'classes': classes, 'n_folds_done': len(tests),
        'oof_macro_f1': oof_f1, **extra_f1,
        'folds': [json.load(open(f)) for f in sorted(glob.glob(f'{FOLD_DIR}/fold[0-9]_score.json'))],
    }
    tmp = f'{OUT_DIR}/scores.json.{os.getpid()}.tmp'
    with open(tmp, 'w') as fp:
        json.dump(scores, fp, indent=2)
    os.replace(tmp, f'{OUT_DIR}/scores.json')
    if verbose:
        ex_s = ' | '.join(f'{k}: {v:.4f}' for k, v in extra_f1.items())
        print(f'[kaydedildi] {len(tests)} fold birleşti | OOF macro F1 (tri-dual): {oof_f1:.4f}' + (f' | {ex_s}' if ex_s else ''), flush=True)
    return scores


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', nargs='+', type=int, required=True)
    ap.add_argument('--tag', default='[DINOv2-L-FT]')
    ap.add_argument('--debug', action='store_true')
    args = ap.parse_args()
    if args.debug:
        CFG.update(epochs=2, head_warmup_epochs=1, save_weights=False)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if torch.cuda.get_device_capability(0)[0] >= 8:
        AMP_DTYPE = torch.bfloat16
    tag = args.tag
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f'{tag} başladı | {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB) | {AMP_DTYPE} | folds {args.folds}', flush=True)

    train_df, test_df, classes = load_meta(args.debug)
    t0 = time.time()
    tr_boxes, te_boxes = load_crop_boxes(train_df['id']), load_crop_boxes(test_df['id'])
    tr_full, tr_crop, tr_wide, tr_cpos = load_tri_images(train_df['path'], tr_boxes)
    te_full, te_crop, te_wide, te_cpos = load_tri_images(test_df['path'], te_boxes)
    ram_mb = (tr_full.nbytes + tr_crop.nbytes + tr_wide.nbytes + te_full.nbytes + te_crop.nbytes + te_wide.nbytes) / (1024 ** 2)
    print(f"{tag} 3-görüşlü veri RAM'de ({ram_mb:.0f} MB, {time.time()-t0:.0f}s) | "
          f"kırpılan: train {len(tr_crop)}/{len(tr_full)}, test {len(te_crop)}/{len(te_full)}", flush=True)

    os.makedirs(FOLD_DIR, exist_ok=True)
    cur_sig = cfg_signature()
    for fold in args.folds:
        oof_f = f'{FOLD_DIR}/fold{fold}_oof.csv'
        tst_f = f'{FOLD_DIR}/fold{fold}_test.csv'
        sc_f = f'{FOLD_DIR}/fold{fold}_score.json'
        if CFG.get('resume', True) and not args.debug and all(os.path.exists(p) for p in [oof_f, tst_f, sc_f]):
            sc_old = json.load(open(sc_f))
            exp_va_n = int((train_df['fold'] == fold).sum())
            got_va_n = len(pd.read_csv(oof_f))
            got_te_n = len(pd.read_csv(tst_f))
            if got_va_n != exp_va_n or got_te_n != len(test_df):
                raise RuntimeError(f'Fold {fold} satır sayısı uyuşmuyor ({got_va_n}!={exp_va_n} veya {got_te_n}!={len(test_df)})')
            if sc_old.get('cfg_sig') != cur_sig:
                raise RuntimeError(f'Fold {fold} farklı ayarlarla eğitilmiş! FORCE_RESTART_FT = True yap.')
            print(f'{tag} >>> fold {fold} doğrulandı ve tamamlanmış (F1={sc_old["f1"]:.4f}), atlanıyor.', flush=True)
            merge_outputs(verbose=False)
            continue

        tf = time.time()
        (tst_dual, tst_crop, tst_full), score, best_state = train_fold(
            fold, train_df, tr_full, tr_crop, tr_wide, tr_cpos,
            te_full, te_crop, te_wide, te_cpos, classes, tag,
        )
        for tag_sfx, arr in [('', tst_dual), ('_crop', tst_crop), ('_full', tst_full)]:
            tdf = pd.DataFrame(arr, columns=classes).assign(id=test_df['id'].values)[['id'] + classes]
            _atomic_csv(tdf, f'{FOLD_DIR}/fold{fold}_test{tag_sfx}.csv')
        tmp_sc = f'{FOLD_DIR}/fold{fold}_score.json.{os.getpid()}.tmp'
        with open(tmp_sc, 'w') as fp:
            json.dump(score, fp)
        os.replace(tmp_sc, sc_f)
        print(f'{tag} >>> fold {fold} bitti (n_val={score["n_val"]}, soup={score["used_soup"]}): '
              f'val F1 dual={score["f1"]:.4f} (crop={score["f1_crop"]:.4f}, full={score["f1_full"]:.4f}), '
              f'best ep {score["best_epoch"]}, {(time.time()-tf)/60:.1f} dk', flush=True)
        merge_outputs()

        if CFG.get('save_weights', False) and not args.debug and best_state is not None:
            try:
                free_gb = shutil.disk_usage(OUT_DIR).free / (1024 ** 3)
                if free_gb > 3.0:
                    w_path = f'{OUT_DIR}/{CFG["exp_name"]}_fold{fold}_fp16.pth'
                    w_tmp = f'{w_path}.{os.getpid()}.tmp'
                    fp16_state = {k: (v.half() if v.is_floating_point() else v) for k, v in best_state.items()}
                    torch.save(fp16_state, w_tmp)
                    os.replace(w_tmp, w_path)
                    print(f'{tag} [ağırlık kaydedildi] {w_path} ({os.path.getsize(w_path)/(1024**2):.0f} MB)', flush=True)
            except Exception as _e:
                print(f'{tag} [uyarı] Ağırlık kaydı atlandı: {_e}', flush=True)
        del best_state
        torch.cuda.empty_cache()
    print(f'{tag} TAMAMLANDI', flush=True)
'''

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


# ---------------------------------------------------------------------------
# Başlık Markdown
# ---------------------------------------------------------------------------
md(r'''
# SENG460 | Notebook 14 (Final): İki Aşamalı `DINOv2` Süper Paketi (A100 ~52–58 dk)

**Neden bu notebook? (Mevcut lider: LB `0.883`, 1. sıraya sadece `0.001` kaldı)**
- Elimizdeki bütün modeller (`EVA-02 iNat21`, `ConvNeXt`, `ViT-L DataComp`) CLIP veya etiketli ön-eğitimli; **Self-Supervised `DINOv2` (`lvd142m` + Register Tokens)** ailesi bizde **%0** temsil ediliyor.
- Bu notebook **"Run all"** ile tek seferde iki tamamlayıcı modeli `exp13` ile **birebir aynı kamera-kümeli 5 fold** üzerinde üretir:
  1. **Aşama 1 (`exp15_dinov2g_probe`, ~10 dk A100):** Donuk **`DINOv2-Giant-Reg4` (1.1B)** @ Native `294×392` (`full` + `crop` + `1.28× wide` + `crops_v2` dedektör öznitelikleri) → sızıntısız **Calibrated LR + 3-Seed Cosine-SWA MLP**. Sıfır fine-tune ezberi ile Private LB için kaya gibi sigorta.
  2. **Aşama 2 (`exp16_dinov2l_reg4_ft`, ~42–45 dk A100):** 5-Fold **`DINOv2-Large-Reg4`** @ Native `294×392` + **LP-FT (1 ep) + LLRD (8 ep)** + **Top-2 Checkpoint Soup** + **3-Görüşlü TTA (`tight + wide + full`)**.
  3. **Aşama 3 (Adli Teşhis & 4 Hazır Submission):** `0.883` (`HYBRID`) birebir doğrulanır, 10 kritik OOD kanarya test görseli ve `Singleton-Cam F1` raporlanır, sabit ağırlıklı 4 temiz `SUB_14DEC_NB14_*.csv` adayı üretilip indirilir.

> **Önemli:** Colab'da **Runtime → Change runtime type → A100 GPU** seçip **Run all** yapman yeterli. Çıktılar her aşama ve her fold sonunda Drive'a (`MyDrive/SENG460/`) atomik kaydedilir; kopma olursa tekrar `Run all` kaldığı yerden devam eder.
''')

# ---------------------------------------------------------------------------
# Hücre 1: Ayarlar, Drive Kontrolü ve 0. Dakika GPU Duman Testi
# ---------------------------------------------------------------------------
code(r'''
RUN_STAGE1_GIANT_PROBE = True    # exp15_dinov2g_probe: Donuk DINOv2-Giant-Reg4 (1.1B) Multi-View + LR & 3-Seed SWA-MLP (~10 dk A100)
RUN_STAGE2_LARGE_FT    = True    # exp16_dinov2l_reg4_ft: 5-Fold DINOv2-Large-Reg4 @ Native 294x392 LP-FT + LLRD + Soup (~42-45 dk A100)
DEBUG                  = False   # True: _debug klasöründe yalnızca hızlı duman testi (Fold 0, 2 epoch)
FORCE_RESTART_PROBE    = False   # True: Stage 1 özellik/tahmin önbelleğini sıfırdan üretir
FORCE_RESTART_FT       = False   # True: Stage 2 foldlarını silip sıfırdan başlatır
SAVE_FT_WEIGHTS        = False   # Varsayılan False (Drive kotasını korur; CSV'ler her fold kaydedilir)

import os, sys, glob, shutil, json, time, gc, subprocess
from google.colab import drive
drive.mount('/content/drive')

DRIVE_DIR = '/content/drive/MyDrive/SENG460'
DATA      = '/content/data'
MD_DIR    = f'{DRIVE_DIR}/megadetector'
OUT_G     = f'{DRIVE_DIR}/exp15_dinov2g_probe' + ('_debug' if DEBUG else '')
OUT_L     = f'{DRIVE_DIR}/exp16_dinov2l_reg4_ft' + ('_debug' if DEBUG else '')
for d in [OUT_G, OUT_L, DATA, MD_DIR]:
    os.makedirs(d, exist_ok=True)

!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install -U timm kaggle huggingface_hub

import torch, timm
import torch.nn as nn

gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
print(f'GPU: {gpu_name} | torch {torch.__version__} | timm {timm.__version__} | DEBUG={DEBUG}')
if 'A100' not in gpu_name:
    print('UYARI: A100 yerine farklı bir GPU atandı! Stage 2 L4/T4 üzerinde çok daha uzun sürebilir.')

def find_exp(cands, need=('oof_probs.csv', 'test_probs.csv')):
    for n in cands:
        p = f'{DRIVE_DIR}/{n}'
        if all(os.path.exists(f'{p}/{f}') for f in need):
            return p
    return None

EXP = {
    'exp01': find_exp(['exp01_convnext_small', 'exp01']),
    'exp03': find_exp(['exp03_convnext_s_pl', 'exp03']),
    'exp07': find_exp(['exp07_convnext_b_clip', 'exp07']),
    'exp08': find_exp(['exp08_md_crop', 'exp08']),
    'exp10': find_exp(['exp10_eva02_inat21_md', 'exp10']),
    'exp12': find_exp(['exp12_vit_l_datacompxl_inat21_md', 'exp12'], ('oof_probs_full.csv', 'test_probs_full.csv')),
    'exp13': find_exp(['exp13_eva02_camgkf_soup', 'exp13']),
}
print('Drive deney yolları:', json.dumps(EXP, indent=2))
missing = [k for k, v in EXP.items() if v is None]
assert not missing, f'Drive üzerinde eksik deney klasörü: {missing}'

CROP_CSV = f'{MD_DIR}/crops_v2.csv'
MD_JSON  = f'{MD_DIR}/md_v5a.json'
assert os.path.exists(CROP_CSV) or os.path.exists(MD_JSON), f'Ne crops_v2.csv ne md_v5a.json var: {MD_DIR}'

# 0. Dakika Model + Head + Prefix Token + Backward Duman Testi
_avail = set(timm.list_pretrained('*dinov2*') or [])
def _res_mn(m):
    return m if m in _avail else f'hf-hub:timm/{m}'

M_GIANT = _res_mn('vit_giant_patch14_reg4_dinov2.lvd142m')
M_LARGE = _res_mn('vit_large_patch14_reg4_dinov2.lvd142m')

class _SmokeWrap(nn.Module):
    def __init__(self, mn):
        super().__init__()
        self.backbone = timm.create_model(mn, pretrained=False, num_classes=0, dynamic_img_size=True, img_size=(294, 392))
        self.npref = int(getattr(self.backbone, 'num_prefix_tokens', 5))
        d = int(self.backbone.num_features)
        self.head = nn.Sequential(nn.LayerNorm(d * 2), nn.Dropout(0.2), nn.Linear(d * 2, 6))
    def forward(self, x):
        f = self.backbone.forward_features(x)
        return self.head(torch.cat([f[:, 0], f[:, self.npref:].mean(1)], -1))

_sw = _SmokeWrap(M_LARGE).cuda()
assert _sw.npref == 5, f'Beklenen num_prefix_tokens=5, gelen={_sw.npref}'
_hn = sum(p.numel() for p in _sw.head.parameters())
assert _hn == 16390, f'Beklenen head param=16390, gelen={_hn}'
_dt = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
with torch.autocast('cuda', dtype=_dt):
    _yo = _sw(torch.randn(2, 3, 294, 392, device='cuda'))
    _yo.sum().backward()
assert _yo.shape == (2, 6)
del _sw, _yo
torch.cuda.empty_cache()
print(f'0. Dakika Duman Testi OK | Giant={M_GIANT} | Large={M_LARGE} | head={_hn:,} param | dtype={_dt}')
''')

# ---------------------------------------------------------------------------
# Hücre 2: Veri İndirme, crops_v2 Kontrolü ve exp13 Fold Kilitleme
# ---------------------------------------------------------------------------
code(r'''
import numpy as np, pandas as pd
from google.colab import userdata

for k in ['KAGGLE_API_TOKEN', 'KAGGLE_USERNAME', 'KAGGLE_KEY']:
    try:
        v = userdata.get(k)
        if v:
            os.environ[k] = v.strip()
    except Exception:
        pass
has_api = 'KAGGLE_API_TOKEN' in os.environ or ('KAGGLE_USERNAME' in os.environ and 'KAGGLE_KEY' in os.environ)

if not os.path.isdir(f'{DATA}/test/test'):
    if os.path.exists(f'{DRIVE_DIR}/seng-460.zip'):
        print('Drive üzerindeki seng-460.zip kopyalanıyor...')
        shutil.copy(f'{DRIVE_DIR}/seng-460.zip', '/content/seng-460.zip')
    elif has_api:
        print('Kaggle API ile seng-460 indiriliyor...')
        !kaggle competitions download -c seng-460 -p /content
    else:
        raise RuntimeError('Veri yok: Secrets içine KAGGLE_API_TOKEN ekle veya MyDrive/SENG460/seng-460.zip yükle.')
    !unzip -q -o /content/seng-460.zip 'train/train/*' 'test/test/*' 'sample_submission.csv' -d {DATA}

if not glob.glob(f'{DATA}/**/train.csv', recursive=True):
    if os.path.exists(f'{DRIVE_DIR}/train.csv'):
        shutil.copy(f'{DRIVE_DIR}/train.csv', f'{DATA}/train.csv')
    elif has_api:
        !kaggle datasets download -d yusufmertyrek/train-csv -p {DATA} --unzip || true

if not glob.glob(f'{DATA}/**/train.csv', recursive=True):
    print('train.csv indirilemedi -> exp13/oof_probs.csv üzerinden birebir oluşturuluyor...')
    pd.read_csv(f"{EXP['exp13']}/oof_probs.csv")[['id', 'label']].to_csv(f'{DATA}/train.csv', index=False)

TRAIN_CSV  = glob.glob(f'{DATA}/**/train.csv', recursive=True)[0]
SAMPLE_SUB = f'{DATA}/sample_submission.csv'
n_tr, n_te = len(os.listdir(f'{DATA}/train/train')), len(os.listdir(f'{DATA}/test/test'))
assert n_tr == 6000 and n_te == 1800 and os.path.exists(SAMPLE_SUB), f'Beklenmeyen dosya sayısı: {n_tr}/{n_te}'

if not os.path.exists(CROP_CSV):
    md_res = json.load(open(MD_JSON))
    animal_ids = [k for k, v in md_res['detection_categories'].items() if v == 'animal']
    W_ORIG, H_ORIG = 384, 288
    def _box_from_dets(keep, min_w_frac, max_area, conf, n_det):
        bx = np.array([[d['bbox'][0]*W_ORIG, d['bbox'][1]*H_ORIG, (d['bbox'][0]+d['bbox'][2])*W_ORIG, (d['bbox'][1]+d['bbox'][3])*H_ORIG] for d in keep])
        x0, y0, x1, y1 = bx[:,0].min(), bx[:,1].min(), bx[:,2].max(), bx[:,3].max()
        m = 0.15 * max(x1 - x0, y1 - y0) + 8.0
        x0, y0, x1, y1 = x0 - m, y0 - m, x1 + m, y1 + m
        w = min(max(x1 - x0, (y1 - y0) * W_ORIG / H_ORIG, min_w_frac * W_ORIG), W_ORIG); h = w * H_ORIG / W_ORIG
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        x0 = min(max(cx - w / 2.0, 0.0), W_ORIG - w); y0 = min(max(cy - h / 2.0, 0.0), H_ORIG - h)
        if w * h > max_area * W_ORIG * H_ORIG:
            return None
        return dict(has_crop=1, x0=x0/W_ORIG, y0=y0/H_ORIG, x1=(x0+w)/W_ORIG, y1=(y0+h)/H_ORIG, md_conf=conf, n_det=n_det, zoom=W_ORIG/w)
    def crop_box_v2(dets, thr=0.18, thr_lo=0.08, min_w_frac=0.25, max_area=0.72):
        conf = max([d['conf'] for d in dets], default=0.0)
        keep = [d for d in dets if d['conf'] >= thr]
        if not keep and conf >= thr_lo:
            keep = [max(dets, key=lambda d: d['conf'])]
        full = dict(has_crop=0, x0=0.0, y0=0.0, x1=1.0, y1=1.0, md_conf=conf, n_det=len(keep), zoom=1.0)
        if not keep:
            return full
        res = _box_from_dets(keep, min_w_frac, max_area, conf, len(keep))
        if res is not None:
            return res
        if len(keep) > 1:
            res_s = _box_from_dets([max(keep, key=lambda d: d['conf'])], min_w_frac, max_area, conf, 1)
            if res_s is not None:
                return res_s
        return full
    rows = []
    for im in md_res['images']:
        f = im['file'].replace('\\', '/')
        dets = [d for d in (im.get('detections') or []) if d['category'] in animal_ids]
        rows.append(dict(id=os.path.splitext(os.path.basename(f))[0], split=f.split('/')[0], **crop_box_v2(dets)))
    pd.DataFrame(rows).to_csv(CROP_CSV, index=False)

crops_df = pd.read_csv(CROP_CSV).set_index('id')
assert len(crops_df) == 7800 and crops_df.index.is_unique

# exp13 Kamera-Kümeli Foldlarını Kilitle (Stage 1, Stage 2 ve exp13 %100 aynı 5 fold!)
C = ['empty', 'gazellegrants', 'gazellethomsons', 'hartebeest', 'impala', 'wildebeest']
c2i = {c: i for i, c in enumerate(C)}
ref13 = pd.read_csv(f"{EXP['exp13']}/oof_probs.csv")[['id', 'label', 'fold']].copy()
assert len(ref13) == 6000 and set(ref13['fold']) == {0, 1, 2, 3, 4}

fa_path = f"{EXP['exp13']}/folds_assignment.csv"
if os.path.exists(fa_path):
    fa = pd.read_csv(fa_path).set_index('id')
    ref13['cam_group'] = fa.loc[ref13['id'], 'cam_group'].values
else:
    from PIL import Image
    import torch.nn.functional as F
    from concurrent.futures import ThreadPoolExecutor
    def _thumb(i):
        im = Image.open(f'{DATA}/train/train/{i}.jpg').convert('RGB')
        w, h = im.size
        im = im.crop((0, 0, w, h - 14)).resize((32, 24), Image.BILINEAR)
        v = np.asarray(im, dtype=np.float32).reshape(-1)
        v -= v.mean()
        return v / (np.linalg.norm(v) + 1e-8)
    with ThreadPoolExecutor(8) as ex:
        V = np.stack(list(ex.map(_thumb, ref13['id'].values)))
    S = V @ V.T
    groups = np.full(len(ref13), -1, dtype=np.int32)
    cid = 0
    for idx_i in range(len(ref13)):
        if groups[idx_i] >= 0:
            continue
        cand = np.where((groups < 0) & (S[idx_i] >= 0.945))[0]
        if len(cand) > 120:
            cand = cand[np.argsort(-S[idx_i, cand])[:120]]
        groups[cand] = cid
        cid += 1
    ref13['cam_group'] = groups

LOCKED_FOLDS_CSV = '/content/folds_exp13_locked.csv'
ref13.to_csv(LOCKED_FOLDS_CSV, index=False)
shutil.copy(LOCKED_FOLDS_CSV, f'{OUT_G}/folds_exp13_locked.csv')
shutil.copy(LOCKED_FOLDS_CSV, f'{OUT_L}/folds_exp13_locked.csv')

tr_ids_all = ref13['id'].values
te_ids_all = pd.read_csv(SAMPLE_SUB)['id'].values
assert len(te_ids_all) == 1800 and len(set(te_ids_all)) == 1800
assert set(tr_ids_all) <= set(crops_df.index) and set(te_ids_all) <= set(crops_df.index)
print(f'Veri ve Kilitli Foldlar Hazır | Fold boyutları: {np.bincount(ref13["fold"]).tolist()} | Sahne kümesi: {ref13["cam_group"].nunique()}')
''')

# ---------------------------------------------------------------------------
# Hücre 3: Aşama 1a — Donuk DINOv2-Giant-Reg4 (1.1B) Özellik Çıkarımı
# ---------------------------------------------------------------------------
md(r'''
## Aşama 1 (`exp15_dinov2g_probe`): Donuk `DINOv2-Giant-Reg4 (1.1B)` Multi-View + LR & 3-Seed SWA-MLP
- Eğitim yok; aşırı öğrenme/kamera ezberi riski sıfıra yakın (~9–11 dk A100).
- Çıkarılan `3072`-boyutlu özellikler Drive'a kaydedilir; kopma olursa kaldığı görüşten devam eder.
''')

code(r'''
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

IMG_H_G, IMG_W_G, TRIM_G = 294, 392, 14
if DEBUG:
    tr_ids_g, te_ids_g = tr_ids_all[:300], te_ids_all[:100]
    y_g, fold_g = ref13['label'].map(c2i).values[:300], ref13['fold'].values[:300]
else:
    tr_ids_g, te_ids_g = tr_ids_all, te_ids_all
    y_g, fold_g = ref13['label'].map(c2i).values, ref13['fold'].values

hc_g = {
    'train': crops_df.loc[tr_ids_g, 'has_crop'].values.astype(bool),
    'test':  crops_df.loc[te_ids_g, 'has_crop'].values.astype(bool),
}
IDS_G = {'train': tr_ids_g, 'test': te_ids_g}
fpath_g = lambda s, v: f'{OUT_G}/feat_{s}_{v}.npy'

def load_view_g(split, i, view):
    im = Image.open(f'{DATA}/{split}/{split}/{i}.jpg').convert('RGB')
    W, H = im.size
    if view == 'full':
        im = im.crop((0, 0, W, H - TRIM_G))
    else:
        r = crops_df.loc[i]
        x0, y0, x1, y1 = r.x0 * W, r.y0 * H, r.x1 * W, r.y1 * H
        if view == 'wide':
            bw, bh = max(8.0, x1 - x0), max(8.0, y1 - y0)
            s = min(1.28, W / bw, H / bh)
            nw, nh = bw * s, bh * s
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            x0 = min(max(cx - nw / 2.0, 0.0), W - nw)
            y0 = min(max(cy - nh / 2.0, 0.0), H - nh)
            x1, y1 = x0 + nw, y0 + nh
        if min(y1, H - TRIM_G) - y0 >= 48:
            y1 = min(y1, H - TRIM_G)
        im = im.crop((x0, y0, x1, y1))
    return np.asarray(im.resize((IMG_W_G, IMG_H_G), Image.BICUBIC), dtype=np.uint8)

if RUN_STAGE1_GIANT_PROBE:
    JOBS_G = [(s, v) for s in ('train', 'test') for v in ('full', 'crop', 'wide')]
    n_exp_g = lambda s, v: len(IDS_G[s]) if v == 'full' else int(hc_g[s].sum())

    if FORCE_RESTART_PROBE:
        for s, v in JOBS_G:
            if os.path.exists(fpath_g(s, v)):
                os.remove(fpath_g(s, v))

    def _valid_npy(p, n_rows):
        if not os.path.exists(p):
            return False
        arr = np.load(p, mmap_mode='r')
        return arr.ndim == 2 and len(arr) == n_rows and arr.shape[1] == 3072

    todo_g = [(s, v) for s, v in JOBS_G if not _valid_npy(fpath_g(s, v), n_exp_g(s, v))]
    print('Stage 1 çıkarılacak özellikler:', todo_g)

    if todo_g:
        DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
        model_g = timm.create_model(M_GIANT, pretrained=True, num_classes=0, dynamic_img_size=True).to(DEV).eval()
        dc = timm.data.resolve_model_data_config(model_g)
        mean_g = torch.tensor(dc['mean'], device=DEV).view(1, 3, 1, 1) * 255.0
        std_g  = torch.tensor(dc['std'],  device=DEV).view(1, 3, 1, 1) * 255.0
        dt_g   = torch.bfloat16 if DEV == 'cpu' or torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        npref_g = int(getattr(model_g, 'num_prefix_tokens', 5))

        @torch.no_grad()
        def embed_g(x):
            with torch.autocast(DEV, dtype=dt_g):
                f = model_g.forward_features(x)
            f = f.float()
            return torch.cat([f[:, 0], f[:, npref_g:].mean(1)], 1)

        BS_G = 32
        with ThreadPoolExecutor(8) as ex:
            for s, v in todo_g:
                ids = IDS_G[s] if v == 'full' else IDS_G[s][hc_g[s]]
                t0, out = time.time(), []
                for k in range(0, len(ids), BS_G):
                    a = np.stack(list(ex.map(lambda i: load_view_g(s, i, v), ids[k:k + BS_G])))
                    x = (torch.from_numpy(a).to(DEV).permute(0, 3, 1, 2).float() - mean_g) / std_g
                    out.append(((embed_g(x) + embed_g(x.flip(3))) / 2.0).cpu().numpy())
                    if k // BS_G == 10:
                        el = time.time() - t0
                        print(f'  [Giant] {s}/{v}: {(k + BS_G) / el:.0f} görsel/s, tahmini {len(ids) * el / (k + BS_G) / 60:.1f} dk', flush=True)
                F_ = np.concatenate(out).astype(np.float32)
                assert len(F_) == n_exp_g(s, v) and F_.shape[1] == 3072 and np.isfinite(F_).all()
                tmp_n = fpath_g(s, v) + f'.{os.getpid()}.tmp.npy'
                np.save(tmp_n, F_)
                os.replace(tmp_n, fpath_g(s, v))
                print(f'  [Giant] {s}/{v}: {F_.shape} {time.time() - t0:.0f}s kaydedildi', flush=True)
        del model_g
        gc.collect()
        if DEV == 'cuda':
            torch.cuda.empty_cache()
    print('Stage 1 DINOv2-Giant özellikleri hazır.')
''')

# ---------------------------------------------------------------------------
# Hücre 4: Aşama 1b — Sızıntısız 5-Fold LR + 3-Seed SWA-MLP Probe
# ---------------------------------------------------------------------------
code(r'''
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, log_loss
import torch.nn.functional as F_nn

if RUN_STAGE1_GIANT_PROBE:
    l2 = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)

    def build_det_tab(ids):
        r = crops_df.loc[ids]
        bw = (r['x1'] - r['x0']).values
        bh = (r['y1'] - r['y0']).values
        arr = np.column_stack([
            r['has_crop'].values,
            r['md_conf'].values,
            np.log1p(r['n_det'].values),
            bw * bh,
            bw,
            bh,
            1.0 / np.maximum(r['zoom'].values, 1.0),
        ]).astype(np.float32)
        return arr

    X_g = {}
    det_g = {}
    for s in ('train', 'test'):
        full = np.load(fpath_g(s, 'full')).astype(np.float32)
        f_full = l2(full)
        f_crop = full.copy()
        if hc_g[s].any():
            fc = l2(np.load(fpath_g(s, 'crop')).astype(np.float32))
            fw = l2(np.load(fpath_g(s, 'wide')).astype(np.float32))
            f_crop[hc_g[s]] = 0.55 * fc + 0.45 * fw
        f_crop = l2(f_crop)
        det_g[s] = build_det_tab(IDS_G[s])
        X_g[s] = {'full': f_full, 'crop': f_crop}

    # 1) Dual-View Multi-C Logistic Regression (StandardScaler her foldda sadece fold != k ile fit edilir)
    O_lr_views, T_lr_views = {}, {}
    for v in ('crop', 'full'):
        Xtr_v = np.concatenate([X_g['train'][v], 0.15 * det_g['train']], axis=1)
        Xte_v = np.concatenate([X_g['test'][v],  0.15 * det_g['test']], axis=1)
        o_sum = np.zeros((len(y_g), 6), dtype=np.float64)
        t_sum = np.zeros((len(te_ids_g), 6), dtype=np.float64)
        c_list = (0.0015, 0.004)
        for c_val in c_list:
            o_c = np.zeros((len(y_g), 6), dtype=np.float64)
            t_c = np.zeros((len(te_ids_g), 6), dtype=np.float64)
            for k in range(5):
                tr_m = (fold_g != k)
                va_m = (fold_g == k)
                pipe = make_pipeline(StandardScaler(), LogisticRegression(C=c_val, max_iter=2000))
                pipe.fit(Xtr_v[tr_m], y_g[tr_m])
                o_c[va_m] = pipe.predict_proba(Xtr_v[va_m])
                t_c += pipe.predict_proba(Xte_v) / 5.0
            o_sum += o_c / len(c_list)
            t_sum += t_c / len(c_list)
        O_lr_views[v], T_lr_views[v] = o_sum, t_sum

    O_lr = 0.72 * O_lr_views['crop'] + 0.28 * O_lr_views['full']
    T_lr = 0.72 * T_lr_views['crop'] + 0.28 * T_lr_views['full']

    # 2) Concat Multi-View 3-Seed Cosine-SWA MLP (val seçimi yok -> son 5 epoch ortalaması)
    X_mlp_tr = np.concatenate([X_g['train']['crop'], 0.65 * X_g['train']['full'], 0.15 * det_g['train']], axis=1)
    X_mlp_te = np.concatenate([X_g['test']['crop'],  0.65 * X_g['test']['full'],  0.15 * det_g['test']],  axis=1)
    DEV_MLP = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    O_mlp = np.zeros((len(y_g), 6), dtype=np.float64)
    T_mlp = np.zeros((len(te_ids_g), 6), dtype=np.float64)
    seeds_mlp = (0, 1, 2)
    n_ep_mlp = 8 if DEBUG else 30
    swa_start = max(1, n_ep_mlp - 5)

    for seed_m in seeds_mlp:
        torch.manual_seed(seed_m)
        np.random.seed(seed_m)
        o_s = np.zeros((len(y_g), 6), dtype=np.float64)
        t_s = np.zeros((len(te_ids_g), 6), dtype=np.float64)
        for k in range(5):
            tr_m = (fold_g != k)
            va_m = (fold_g == k)
            sc_m = StandardScaler().fit(X_mlp_tr[tr_m])
            x_tr = torch.tensor(sc_m.transform(X_mlp_tr[tr_m]), dtype=torch.float32, device=DEV_MLP)
            y_tr = torch.tensor(y_g[tr_m], dtype=torch.long, device=DEV_MLP)
            x_va = torch.tensor(sc_m.transform(X_mlp_tr[va_m]), dtype=torch.float32, device=DEV_MLP)
            x_te = torch.tensor(sc_m.transform(X_mlp_te),       dtype=torch.float32, device=DEV_MLP)

            net = nn.Sequential(
                nn.Dropout(0.45), nn.Linear(X_mlp_tr.shape[1], 512), nn.LayerNorm(512), nn.GELU(),
                nn.Dropout(0.40), nn.Linear(512, 128),               nn.LayerNorm(128), nn.GELU(),
                nn.Dropout(0.25), nn.Linear(128, 6),
            ).to(DEV_MLP)
            opt_m = torch.optim.AdamW(net.parameters(), lr=7e-4, weight_decay=3e-2)
            sch_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=n_ep_mlp, eta_min=2e-5)

            va_acc_sum = np.zeros((int(va_m.sum()), 6), dtype=np.float64)
            te_acc_sum = np.zeros((len(te_ids_g), 6), dtype=np.float64)
            n_swa = 0
            bs_m = 128
            for ep_m in range(n_ep_mlp):
                net.train()
                perm_m = torch.randperm(len(x_tr), device=DEV_MLP)
                for ii in range(0, len(x_tr), bs_m):
                    idx_b = perm_m[ii:ii + bs_m]
                    opt_m.zero_grad(set_to_none=True)
                    loss_m = F_nn.cross_entropy(net(x_tr[idx_b]), y_tr[idx_b], label_smoothing=0.08)
                    loss_m.backward()
                    opt_m.step()
                sch_m.step()
                if ep_m >= swa_start:
                    net.eval()
                    with torch.no_grad():
                        va_acc_sum += F_nn.softmax(net(x_va), dim=-1).cpu().numpy()
                        te_acc_sum += F_nn.softmax(net(x_te), dim=-1).cpu().numpy()
                    n_swa += 1
            o_s[va_m] = va_acc_sum / n_swa
            t_s += (te_acc_sum / n_swa) / 5.0
            del net, opt_m, sch_m, x_tr, y_tr, x_va, x_te
        O_mlp += o_s / len(seeds_mlp)
        T_mlp += t_s / len(seeds_mlp)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    O_dinoG = 0.50 * O_lr + 0.50 * O_mlp
    T_dinoG = 0.50 * T_lr + 0.50 * T_mlp

    f1_fn_g = lambda P: f1_score(y_g, P.argmax(1), average='macro')
    ll_fn_g = lambda P: log_loss(y_g, np.clip(P, 1e-6, 1.0))
    print(f'DINOv2-G LR (crop/full): {f1_fn_g(O_lr_views["crop"]):.4f} / {f1_fn_g(O_lr_views["full"]):.4f} | Dual LR: {f1_fn_g(O_lr):.4f} (LL {ll_fn_g(O_lr):.4f})')
    print(f'DINOv2-G 3-Seed SWA-MLP: {f1_fn_g(O_mlp):.4f} (LL {ll_fn_g(O_mlp):.4f})')
    print(f'>>> Stage 1 FINAL (0.50*LR + 0.50*MLP): OOF {f1_fn_g(O_dinoG):.4f} | LL {ll_fn_g(O_dinoG):.4f}')

    if not DEBUG:
        iso_mask_g = (pd.Series(ref13['cam_group'].values).map(pd.Series(ref13['cam_group'].values).value_counts()).values == 1)
        print(f'>>> Stage 1 Singleton-Cam F1 (n={iso_mask_g.sum()}): {f1_score(y_g[iso_mask_g], O_dinoG[iso_mask_g].argmax(1), average="macro"):.4f}')

    def _save_atomic_csv(df, p):
        tmp = f'{p}.{os.getpid()}.tmp'
        df.to_csv(tmp, index=False)
        os.replace(tmp, p)

    oof_g_df = pd.DataFrame(O_dinoG, columns=C)
    oof_g_df.insert(0, 'id', tr_ids_g)
    oof_g_df.insert(1, 'label', [C[i] for i in y_g])
    oof_g_df.insert(2, 'fold', fold_g)
    _save_atomic_csv(oof_g_df, f'{OUT_G}/oof_probs.csv')
    _save_atomic_csv(pd.DataFrame(T_dinoG, columns=C).assign(id=te_ids_g), f'{OUT_G}/test_probs.csv')
    _save_atomic_csv(pd.DataFrame({'id': te_ids_g, 'label': np.array(C)[T_dinoG.argmax(1)]}), f'{OUT_G}/submission.csv')
    with open(f'{OUT_G}/scores.json', 'w') as fp:
        json.dump({
            'oof_macro_f1': float(f1_fn_g(O_dinoG)),
            'oof_log_loss': float(ll_fn_g(O_dinoG)),
            'lr_f1': float(f1_fn_g(O_lr)),
            'mlp_f1': float(f1_fn_g(O_mlp)),
        }, fp, indent=2)

    # Erken Sigorta Submission (Stage 2 beklenirken bile hazır!)
    if not DEBUG:
        def _ld_p(e):
            oo = pd.read_csv(f'{EXP[e]}/oof_probs.csv').set_index('id').loc[tr_ids_g, C].values
            tt = pd.read_csv(f'{EXP[e]}/test_probs.csv').set_index('id').loc[te_ids_g, C].values
            return oo, tt
        _e10, _e13 = _ld_p('exp10'), _ld_p('exp13')
        _ens4_o = sum(_ld_p(k)[0] for k in ('exp01', 'exp03', 'exp07', 'exp08')) / 4.0
        _ens4_t = sum(_ld_p(k)[1] for k in ('exp01', 'exp03', 'exp07', 'exp08')) / 4.0
        def _geo_m(ps, ws):
            z = sum(w * np.log(np.clip(p, 1e-6, 1.0)) for p, w in zip(ps, ws))
            z = np.exp(z - z.max(1, keepdims=True))
            return z / z.sum(1, keepdims=True)
        _o_s4 = _geo_m([_e10[0], _e13[0], O_dinoG, _ens4_o], [0.374, 0.306, 0.140, 0.180])
        _t_s4 = _geo_m([_e10[1], _e13[1], T_dinoG, _ens4_t], [0.374, 0.306, 0.140, 0.180])
        _fn_s4 = 'SUB_14DEC_NB14_4_SAFE_GIANT_eva_dinoG_ens4.csv'
        _sub_s4 = pd.DataFrame({'id': te_ids_g, 'label': np.array(C)[_t_s4.argmax(1)]})
        _save_atomic_csv(_sub_s4, f'{OUT_G}/{_fn_s4}')
        _save_atomic_csv(_sub_s4, f'/content/{_fn_s4}')
        print(f'Erken Sigorta Dosyası Hazır ({_fn_s4}): OOF {f1_fn_g(_o_s4):.4f} | LL {ll_fn_g(_o_s4):.4f}')
''')

# ---------------------------------------------------------------------------
# Hücre 5: Aşama 2 Eğitim Scripti (%%writefile /content/train_nb14.py)
# ---------------------------------------------------------------------------
md(r'''
## Aşama 2 (`exp16_dinov2l_reg4_ft`): 5-Fold `DINOv2-Large-Reg4` @ Native `294×392` Fine-Tuning
- `exp13` ile **%100 aynı kamera-kümeli 5 fold** (`LOCKED_FOLDS_CSV`).
- `1` ep LP head warmup + `8` ep LLRD (`0.90`) + Top-2 Checkpoint Soup + 3-Görüşlü TTA (`tight + wide + full`).
- Arka plan (`Popen`) mimarisi sayesinde canlı izleme hücresi durdurulsa bile eğitim kesilmez; her fold sonunda CSV'ler Drive'a yazılır.
''')

code("%%writefile /content/train_nb14.py\n" + TRAIN_NB14_PY)

# ---------------------------------------------------------------------------
# Hücre 6: Stage 2 Arka Plan Başlatıcısı
# ---------------------------------------------------------------------------
code(r'''
PID_FILE  = '/content/train_nb14.pid'
LOG_FILE  = '/content/train_nb14.log'
EXIT_FILE = '/content/train_nb14.exitcode'

def _is_pid_alive(pid):
    try:
        os.kill(pid, 0)
        st = open(f'/proc/{pid}/stat').read().split()[2]
        return st != 'Z'
    except Exception:
        return False

if RUN_STAGE2_LARGE_FT:
    cfg_ft = dict(
        exp_name='exp16_dinov2l_reg4_ft',
        model_name=M_LARGE,
        img_h=294, img_w=392,
        epochs=9, head_warmup_epochs=1, warmup_epochs=1,
        batch_size=16, grad_accum=2,
        lr=3.5e-5, head_lr=1.5e-4, head_warmup_lr=1e-3, llrd=0.90,
        drop_path_rate=0.25, crop_scale_min=0.60, color_strength=1.0, gray_p=0.06,
        crop_csv=CROP_CSV, trim_banner_px=14, p_crop_train=0.72, dual_crop_w=0.72,
        wide_scale=1.25, tta_tight_w=0.60, use_soup=True,
        fold_mode='locked_exp13', seed=2026, tta=True,
        save_weights=SAVE_FT_WEIGHTS, resume=not FORCE_RESTART_FT,
    )
    os.environ.update(
        TRAIN_CSV=TRAIN_CSV,
        TRAIN_DIR=f'{DATA}/train/train',
        TEST_DIR=f'{DATA}/test/test',
        SAMPLE_SUB=SAMPLE_SUB,
        LOCKED_FOLDS_CSV=LOCKED_FOLDS_CSV,
        OUT_DIR=OUT_L,
        CFG_JSON=json.dumps(cfg_ft),
    )

    running_pid = None
    if os.path.exists(PID_FILE):
        try:
            _p = int(open(PID_FILE).read().strip())
            if _is_pid_alive(_p):
                running_pid = _p
        except Exception:
            pass

    if running_pid is not None:
        print(f'Stage 2 eğitimi arka planda zaten çalışıyor (PID {running_pid}). Log: {LOG_FILE}')
    else:
        if FORCE_RESTART_FT or DEBUG:
            shutil.rmtree(f'{OUT_L}/folds', ignore_errors=True)
        for f_rm in [LOG_FILE, EXIT_FILE]:
            if os.path.exists(f_rm):
                os.remove(f_rm)
        folds_arg = ['0'] if DEBUG else ['0', '1', '2', '3', '4']
        cmd = [sys.executable, '-u', '/content/train_nb14.py', '--folds', *folds_arg, '--tag', '[DINOv2-L-FT]']
        if DEBUG:
            cmd.append('--debug')
        runner_py = (
            f"import subprocess, sys; "
            f"rc = subprocess.call({cmd!r}); "
            f"open({EXIT_FILE!r}, 'w').write(str(rc)); "
            f"sys.exit(rc)"
        )
        log_fp = open(LOG_FILE, 'w', encoding='utf-8')
        proc = subprocess.Popen(
            [sys.executable, '-u', '-c', runner_py],
            stdout=log_fp, stderr=subprocess.STDOUT,
            env=os.environ.copy(), start_new_session=True,
        )
        with open(PID_FILE, 'w') as fp:
            fp.write(str(proc.pid))
        print(f'Stage 2 arka plan eğitimi başlatıldı | PID: {proc.pid} | folds: {folds_arg} | OUT_DIR: {OUT_L}')
else:
    print('RUN_STAGE2_LARGE_FT = False -> Stage 2 atlandı.')
''')

# ---------------------------------------------------------------------------
# Hücre 7: Stage 2 Canlı Log İzleyicisi
# ---------------------------------------------------------------------------
code(r'''
if RUN_STAGE2_LARGE_FT:
    pid = int(open(PID_FILE).read().strip())
    pos = 0
    print(f'Stage 2 log izleniyor (PID {pid})... Ara kontrol için durdurabilirsin, eğitim arkada devam eder.\n' + '-'*80)
    try:
        while True:
            if os.path.exists(LOG_FILE):
                with open(LOG_FILE, 'r', encoding='utf-8', errors='replace') as lf:
                    lf.seek(pos)
                    chunk = lf.read()
                    if chunk:
                        print(chunk, end='', flush=True)
                        pos = lf.tell()
            if os.path.exists(EXIT_FILE):
                with open(LOG_FILE, 'r', encoding='utf-8', errors='replace') as lf:
                    lf.seek(pos)
                    tail = lf.read()
                    if tail:
                        print(tail, end='', flush=True)
                rc = int(open(EXIT_FILE).read().strip())
                if rc != 0:
                    raise RuntimeError(f'train_nb14.py hata koduyla sonlandı: exit_code={rc}')
                print('\n' + '-'*80 + '\nStage 2 eğitimi başarıyla TAMAMLANDI (exit_code=0).')
                break
            if not _is_pid_alive(pid):
                if os.path.exists(LOG_FILE):
                    with open(LOG_FILE, 'r', encoding='utf-8', errors='replace') as lf:
                        lf.seek(pos)
                        tail = lf.read()
                        if tail:
                            print(tail, end='', flush=True)
                raise RuntimeError(f'Stage 2 süreci (PID {pid}) çıkış kodu yazmadan durdu! Logu kontrol et.')
            time.sleep(2.0)
    except KeyboardInterrupt:
        print(f'\n[İzleme durduruldu] Stage 2 eğitimi (PID {pid}) ÇALIŞMAYA DEVAM EDİYOR: alive={_is_pid_alive(pid)}')
''')

# ---------------------------------------------------------------------------
# Hücre 8: Aşama 3 — Adli Teşhis, 0.883 Doğrulama & 4 Stratejik Submission
# ---------------------------------------------------------------------------
md(r'''
## Aşama 3: Adli Karşılaştırma, 10 OOD Kanarya Testi & 4 Final Submission Adayı
- Önce **`0.883` (`HYBRID`)** dosyası birebir yeniden üretilip doğrulanır.
- Kısmi fold (ör. 3–4 fold) durumunda bile `inner join` ile hatasız çalışır.
- Sabit ağırlıklı 4 temiz `SUB_14DEC_NB14_*.csv` adayı üretir ve yükleme rehberini basar.
''')

code(r'''
from sklearn.metrics import classification_report, f1_score, log_loss

download_list = []

if DEBUG:
    print('DEBUG duman testi başarıyla tamamlandı! Gerçek çalıştırma için DEBUG = False yapıp Run all yap.')
else:
    if RUN_STAGE2_LARGE_FT:
        sys.path.insert(0, '/content')
        import importlib, train_nb14
        importlib.reload(train_nb14)
        sc_ft = train_nb14.merge_outputs(verbose=True)
    else:
        sc_ft = None

    ss = pd.read_csv(SAMPLE_SUB)
    te_ids = ss['id'].values
    C_arr = np.array(C)

    has_g = os.path.exists(f'{OUT_G}/oof_probs.csv') and os.path.exists(f'{OUT_G}/test_probs.csv')
    has_l = os.path.exists(f'{OUT_L}/oof_probs.csv') and os.path.exists(f'{OUT_L}/test_probs.csv')
    assert has_g or has_l, 'Ne Stage 1 ne de Stage 2 çıktısı bulunamadı!'

    if has_l:
        oof_l_df = pd.read_csv(f'{OUT_L}/oof_probs.csv')
        done_ids = oof_l_df['id'].values
        done_folds = sorted(oof_l_df['fold'].unique().tolist())
    else:
        oof_g_df = pd.read_csv(f'{OUT_G}/oof_probs.csv')
        done_ids = oof_g_df['id'].values
        done_folds = sorted(oof_g_df['fold'].unique().tolist())

    n_done = len(done_folds)
    lf_sub = ref13.set_index('id').loc[done_ids]
    y_sub = lf_sub['label'].map(c2i).values
    folds_sub = lf_sub['fold'].values
    cam_grp_sub = lf_sub['cam_group'].values
    iso_sub = (pd.Series(cam_grp_sub).map(pd.Series(cam_grp_sub).value_counts()).values == 1)

    def load_p(d, sfx=''):
        o = pd.read_csv(f'{d}/oof_probs{sfx}.csv').set_index('id').loc[done_ids, C].values
        t = pd.read_csv(f'{d}/test_probs{sfx}.csv').set_index('id').loc[te_ids, C].values
        assert np.isfinite(o).all() and np.isfinite(t).all()
        return o, t

    P = {e: load_p(EXP[e]) for e in ('exp01', 'exp03', 'exp07', 'exp08', 'exp10', 'exp13')}
    P['ens4'] = tuple(sum(P[e][i] for e in ('exp01', 'exp03', 'exp07', 'exp08')) / 4.0 for i in (0, 1))
    P['e12f'] = load_p(EXP['exp12'], '_full')
    if has_g:
        P['dinoG'] = load_p(OUT_G)
    if has_l:
        P['dinoL'] = load_p(OUT_L)

    def geo(spec):
        zo = sum(w * np.log(np.clip(P[k][0], 1e-6, 1.0)) for k, w in spec.items())
        zo = np.exp(zo - zo.max(1, keepdims=True)); zo /= zo.sum(1, keepdims=True)
        zt = sum(w * np.log(np.clip(P[k][1], 1e-6, 1.0)) for k, w in spec.items())
        zt = np.exp(zt - zt.max(1, keepdims=True)); zt /= zt.sum(1, keepdims=True)
        return zo, zt

    HYB   = geo({'exp10': 0.55 * 0.70, 'exp13': 0.45 * 0.70, 'e12f': 0.12, 'ens4': 0.18})
    CONS  = geo({'exp10': 0.375, 'exp13': 0.375, 'ens4': 0.25})
    PURE  = geo({'exp10': 0.50, 'exp13': 0.50})
    G75   = geo({'exp10': 0.75, 'ens4': 0.25})

    f1_s = lambda arr: float(f1_score(y_sub, arr.argmax(1), average='macro'))
    ll_s = lambda arr: float(log_loss(y_sub, np.clip(arr, 1e-6, 1.0)))

    # 1) Zorunlu Sağlamlık Kontrolü: 0.883 HYBRID birebir yeniden üretimi
    if len(done_ids) == 6000:
        assert abs(f1_s(HYB[0]) - 0.9202) < 2e-4, f'HYBRID OOF tutmadı: {f1_s(HYB[0]):.4f}'
    hyb_ref_csv = f"{EXP['exp13']}/SUB_14DEC_NB12_4_HYBRID_eva10x_12full12_ens4.csv"
    if os.path.exists(hyb_ref_csv):
        hyb_ref_lab = pd.read_csv(hyb_ref_csv).set_index('id').loc[te_ids, 'label'].values
        n_bad = int((C_arr[HYB[1].argmax(1)] != hyb_ref_lab).sum())
        assert n_bad == 0, f'HYBRID test etiketleri {n_bad} satırda uyuşmadı!'
        print('Doğrulama 1 OK: 0.883 HYBRID dosyası 1800/1800 birebir yeniden üretildi.')

    # 2) 10 OOD Kanarya Test Görseli Kontrolü (exp12 geo50 0.858 hatasını ayrıştıran satırlar)
    canary_idx = np.array([], dtype=int)
    if os.path.exists(f"{EXP['exp12']}/test_probs.csv"):
        t12_full_file = pd.read_csv(f"{EXP['exp12']}/test_probs.csv").set_index('id').loc[te_ids, C].values
        z10_12 = 0.50 * np.log(np.clip(P['exp10'][1], 1e-6, 1.0)) + 0.50 * np.log(np.clip(t12_full_file, 1e-6, 1.0))
        p_0858 = z10_12.argmax(1)
        a_hyb, a_cons, a_pure, a_g75 = HYB[1].argmax(1), CONS[1].argmax(1), PURE[1].argmax(1), G75[1].argmax(1)
        canary_idx = np.where((p_0858 != a_hyb) & (p_0858 != a_cons) & (p_0858 != a_pure) & (p_0858 != a_g75))[0]
        print(f'Doğrulama 2 OK: {len(canary_idx)} adet OOD kanarya test görseli belirlendi.')

    # Aday Karışımlar (Sabit Ağırlıklar)
    cands = {}
    if has_l and has_g and n_done >= 2:
        cands['1_MEGA_CLEAN (EVA10x+DINO_L_FT+DINO_G+ens4)'] = (
            geo({'exp10': 0.297, 'exp13': 0.243, 'dinoL': 0.200, 'dinoG': 0.100, 'ens4': 0.160}),
            'SUB_14DEC_NB14_1_MEGA_CLEAN_eva_dinoFT_dinoG_ens4.csv',
        )
        cands['2_MEGA_HYBRID (+ %9 exp12_full)'] = (
            geo({'exp10': 0.275, 'exp13': 0.225, 'dinoL': 0.180, 'dinoG': 0.080, 'e12f': 0.090, 'ens4': 0.150}),
            'SUB_14DEC_NB14_2_MEGA_HYBRID_eva_dinoFT_dinoG_12f_ens4.csv',
        )
    if has_l and n_done >= 2:
        cands['3_FT_DUO (EVA10x+DINO_L_FT+ens4)'] = (
            geo({'exp10': 0.330, 'exp13': 0.270, 'dinoL': 0.220, 'ens4': 0.180}),
            'SUB_14DEC_NB14_3_FT_DUO_eva_dinoFT_ens4.csv',
        )
    if has_g:
        cands['4_SAFE_GIANT (EVA10x+DINO_G+ens4)'] = (
            geo({'exp10': 0.374, 'exp13': 0.306, 'dinoG': 0.140, 'ens4': 0.180}),
            'SUB_14DEC_NB14_4_SAFE_GIANT_eva_dinoG_ens4.csv',
        )

    save_dir = OUT_L if has_l else OUT_G
    def save_sub(probs, fname):
        df = pd.DataFrame({'id': te_ids, 'label': C_arr[probs.argmax(1)]})
        assert len(df) == 1800 and (df['id'].values == te_ids).all() and df['label'].isin(C).all()
        p_drv = f'{save_dir}/{fname}'
        tmp = f'{p_drv}.{os.getpid()}.tmp'
        df.to_csv(tmp, index=False); os.replace(tmp, p_drv)
        shutil.copy(p_drv, f'/content/{fname}')
        return p_drv

    ff_cons = [f1_score(y_sub[folds_sub == k], CONS[0][folds_sub == k].argmax(1), average='macro') for k in done_folds]
    ff_hyb  = [f1_score(y_sub[folds_sub == k], HYB[0][folds_sub == k].argmax(1),  average='macro') for k in done_folds]

    rows_report = [
        ('exp10 (Stratified EVA02, LB 0.881)', P['exp10'], None),
        ('exp13 (CamGKF EVA02)', P['exp13'], None),
    ]
    if has_g:
        rows_report.append(('exp15 (Frozen DINOv2-G Probe)', P['dinoG'], None))
    if has_l:
        rows_report.append((f'exp16 (DINOv2-L FT, {n_done} fold)', P['dinoL'], None))
    rows_report.extend([
        ('REF CONS   (LB 0.882)', CONS, None),
        ('REF HYBRID (LB 0.883)', HYB, None),
    ])
    for cname, (pair, fn) in cands.items():
        download_list.append(save_sub(pair[1], fn))
        rows_report.append((cname, pair, fn))

    print('\n' + '=' * 128)
    print(f'KARŞILAŞTIRMA TABLOSU ({n_done}/5 kamera-kümeli fold, {len(done_ids)} OOF, {int(iso_sub.sum())} tekil-kamera görseli)')
    print('=' * 128)
    hyb_lab_arr = HYB[1].argmax(1)
    cons_lab_arr = CONS[1].argmax(1)

    for label_r, (Po, Pt), fn_r in rows_report:
        f_all = f1_s(Po)
        f_iso = float(f1_score(y_sub[iso_sub], Po[iso_sub].argmax(1), average='macro'))
        ll_v = ll_s(Po)
        ff_r = [f1_score(y_sub[folds_sub == k], Po[folds_sub == k].argmax(1), average='macro') for k in done_folds]
        wc = sum(a > b for a, b in zip(ff_r, ff_cons))
        wh = sum(a > b for a, b in zip(ff_r, ff_hyb))
        dh = int((Pt.argmax(1) != hyb_lab_arr).sum())
        dc = int((Pt.argmax(1) != cons_lab_arr).sum())
        can_s = f'{int((Pt.argmax(1)[canary_idx] == hyb_lab_arr[canary_idx]).sum())}/{len(canary_idx)}' if len(canary_idx) else 'N/A'
        print(f'{label_r:44s} | OOF {f_all:.4f} | IsoCam {f_iso:.4f} | LL {ll_v:.4f} | vsC {wc}/{n_done} vsH {wh}/{n_done} | Can {can_s:5s} | dH {dh:3d} dC {dc:3d}')

    print('\n--- Sınıf Bazlı OOF F1 & Hata Korelasyonu ---')
    for label_r, (Po, _), _ in rows_report:
        cf = f1_score(y_sub, Po.argmax(1), average=None)
        cf_s = ' '.join(f'{c[:5]}={v:.3f}' for c, v in zip(C, cf))
        print(f'{label_r:44s} | {cf_s}')

    err_fn = lambda Q: (Q.argmax(1) != y_sub).astype(float)
    print('\nHata Korelasyonu (Pearson r vs exp13):', {
        k: round(float(np.corrcoef(err_fn(P['exp13'][0]), err_fn(P[k][0]))[0, 1]), 3)
        for k in P if k not in ('exp13',)
    })

    print('\n--- Üretilen Submissionların Test Sınıf Dağılımları ---')
    for cname, (_, Pt), fn_r in rows_report:
        if fn_r:
            vc = pd.Series(C_arr[Pt.argmax(1)]).value_counts().reindex(C, fill_value=0).to_dict()
            print(f'  {fn_r:58s} -> {vc}')

    # Kalite kapısı & Net Karar Özeti
    g_ok = has_g and f1_s(P['dinoG'][0]) >= 0.885
    l_ok = has_l and n_done >= 2 and f1_s(P['dinoL'][0]) >= 0.900
    print('\n' + '=' * 80)
    print('SONUÇ ÖZETİ & SON 3-4 HAK YÜKLEME REHBERİ')
    print('=' * 80)
    if has_g:
        print(f'  exp15 (DINOv2-G Probe)  : OOF {f1_s(P["dinoG"][0]):.4f} | {"GEÇTİ (>=0.885)" if g_ok else "ZAYIF (<0.885)"}')
    if has_l:
        print(f'  exp16 (DINOv2-L FT {n_done}f)  : OOF {f1_s(P["dinoL"][0]):.4f} | {"GEÇTİ (>=0.900)" if l_ok else "ZAYIF (<0.900)"}')
    for cname, (Po, _), fn_r in rows_report:
        if fn_r:
            ll_ok = ll_s(Po) < ll_s(HYB[0])
            print(f'  -> {fn_r:56s} | OOF {f1_s(Po):.4f} | LL {ll_s(Po):.4f} ({"< HYBRID" if ll_ok else ">= HYBRID"})')

    # İndirme için özet OOF/Test kopyaları
    if has_g:
        shutil.copy(f'{OUT_G}/oof_probs.csv', '/content/exp15_dinov2g_oof_probs.csv')
        shutil.copy(f'{OUT_G}/test_probs.csv', '/content/exp15_dinov2g_test_probs.csv')
        download_list.extend(['/content/exp15_dinov2g_oof_probs.csv', '/content/exp15_dinov2g_test_probs.csv'])
    if has_l:
        shutil.copy(f'{OUT_L}/oof_probs.csv', '/content/exp16_dinov2l_ft_oof_probs.csv')
        shutil.copy(f'{OUT_L}/test_probs.csv', '/content/exp16_dinov2l_ft_test_probs.csv')
        shutil.copy(f'{OUT_L}/scores.json', '/content/exp16_dinov2l_ft_scores.json')
        download_list.extend([
            '/content/exp16_dinov2l_ft_oof_probs.csv',
            '/content/exp16_dinov2l_ft_test_probs.csv',
            '/content/exp16_dinov2l_ft_scores.json',
        ])
''')

# ---------------------------------------------------------------------------
# Hücre 9: Çıktıları İndir
# ---------------------------------------------------------------------------
code(r'''
from google.colab import files
for p in dict.fromkeys(download_list):
    if os.path.exists(p):
        print('İndiriliyor:', p)
        files.download(p)
''')

for c in cells:
    c["source"] = c["source"].splitlines(keepends=True)

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"gpuType": "A100", "machine_shape": "hm"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Notebook 14 üretildi:", out_path)
