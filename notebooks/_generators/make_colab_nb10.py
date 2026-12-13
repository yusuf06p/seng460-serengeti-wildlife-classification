"""Notebook 10 (Colab): EVA-02 (iNat21 10.000 tür ön-eğitimli ViT) + 2 Aşamalı Fine-Tuning (LP-FT + LLRD)
+ MegaDetector Akıllı Kırpma & Dual-View (Kırpma + Tam Görsel) -> Mevcut 0.854 (4'lü ensemble) ile birleştirme.

Kullanım:
  python notebooks/_generators/make_colab_nb10.py notebooks/_generators/train_colab_base.py notebooks/10_eva02_inat21_md_colab.ipynb
"""
import json, sys

base_path = sys.argv[1]
out_path = sys.argv[2]
DEFAULT_PRESET = sys.argv[3] if len(sys.argv) > 3 else 'exp10_eva02_inat21_md'
src = open(base_path, encoding='utf-8').read()


def patch(old, new, count=1):
    global src
    assert src.count(old) == count, (old[:70], src.count(old))
    src = src.replace(old, new)


# 1) CFG: 2 aşamalı fine-tuning (LP-FT + LLRD), grad_accum, akıllı kırpma + Dual-View alanları
patch("""    tta             = True,    # orijinal + yatay flip ortalaması
    save_weights    = False,   # True: fold ağırlıklarını .pth kaydeder (~200MB/fold)
)
""", """    tta                = True,     # orijinal + yatay flip ortalaması
    save_weights       = False,    # True: fold ağırlıklarını .pth kaydeder
    grad_accum         = 1,        # efektif batch = batch_size * grad_accum
    grad_checkpoint    = 'auto',   # 'auto': <20GB VRAM GPU'da (ör. T4) açar, L4/A100'de hız için kapalı tutar
    head_warmup_epochs = 1,        # Aşama 1 (LP): omurga donuk, sadece 6-sınıf head ısıtılır (OOD koruması)
    head_warmup_lr     = 1e-3,     # Aşama 1 head öğrenme oranı
    head_lr            = 1.5e-4,   # Aşama 2 head öğrenme oranı
    llrd               = 0.92,     # Aşama 2 katman bazlı LR çarpımı (üstten alta doğru azalır)
    min_lr_ratio       = 0.05,     # Cosine takvim alt sınırı (lr * min_lr_ratio)
    crop_scale_min     = 0.6,      # RandomResizedCrop alan alt sınırı
    color_strength     = 1.0,      # parlaklık/kontrast/doygunluk çarpanı
    gray_p             = 0.0,      # rastgele gri tonlama olasılığı
    crop_csv           = '',       # MegaDetector kırpma kutuları CSV yolu
    trim_banner_px     = 14,       # tam görsellerde alttaki kamera marka/tarih şeridini kırp (288px yüksekliğin son 14px'i)
    p_crop_train       = 0.80,     # eğitimde has_crop=1 görsellerde kırpılmış görüntüyü seçme olasılığı (%20 tam görsel)
    dual_crop_w        = 0.75,     # tahmin/val sırasında has_crop=1 görsellerde P_dual = w*P_crop + (1-w)*P_full
    resume             = True,     # True: yarım kalan çalışmada bitmiş fold'ları atlar
)
CFG.update(json.loads(os.environ.get('CFG_JSON', '{}')))   # notebook'taki PRESET buradan gelir
""")

# 2) Bellek düzeni: CNN'lerde channels_last hızlı, ViT/EVA'da standart contiguous NCHW güvenli ve hızlı
patch("AMP_DTYPE = torch.float16   # __main__ içinde GPU'ya göre ayarlanır\n",
      "AMP_DTYPE = torch.float16   # __main__ içinde GPU'ya göre ayarlanır\n"
      "MEM_FMT   = torch.contiguous_format\n")

# 3) Görsel yükleme: Tam görsel (alt şerit temizlenmiş) + Seyrek Kırpma dizisi (RAM dostu Dual-View)
patch("""def load_images(paths):
    H, W = CFG['img_h'], CFG['img_w']
    def load(p):
        im = Image.open(p).convert('RGB')
        if im.size != (W, H):
            im = im.resize((W, H), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)
    with ThreadPoolExecutor(8) as ex:
        return np.stack(list(ex.map(load, paths)))


def get_batch(imgs, idx):
    # uint8 NHWC numpy -> float NCHW GPU (0-255)
    x = torch.from_numpy(imgs[idx]).to(DEVICE, non_blocking=True)
    return x.permute(0, 3, 1, 2).float().contiguous(memory_format=torch.channels_last)
""", """def load_crop_boxes(ids):
    if not CFG['crop_csv']:
        return [None] * len(ids)
    cb = pd.read_csv(CFG['crop_csv']).set_index('id')
    missing = [i for i in ids if i not in cb.index]
    assert not missing, f'crop_csv içinde olmayan id: {len(missing)} (ör. {missing[:3]})'
    cb = cb.loc[list(ids)]
    return [tuple(r) if h else None for h, r in zip(cb['has_crop'].values, cb[['x0', 'y0', 'x1', 'y1']].values)]


def load_dual_images(paths, boxes=None):
    \"\"\"Hem tam görselleri (alt kamera şeridi kırpılmış) hem de sadece has_crop=1 olan kırpılmış görselleri RAM'e yükler.\"\"\"
    H, W = CFG['img_h'], CFG['img_w']
    trim_px = int(CFG.get('trim_banner_px', 0))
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

    def load_crop(a):
        p, bx = a
        im = Image.open(p).convert('RGB')
        ow, oh = im.size
        x0, y0, x1, y1 = bx[0] * ow, bx[1] * oh, bx[2] * ow, bx[3] * oh
        if trim_px > 0 and oh > trim_px + 64 and (min(y1, oh - trim_px) - y0) >= 48:
            y1 = min(y1, oh - trim_px)
        im = im.crop((x0, y0, x1, y1)).resize((W, H), Image.BICUBIC)
        return np.asarray(im, dtype=np.uint8)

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
            crop_imgs = np.stack(list(ex.map(load_crop, crop_jobs)))
    else:
        crop_imgs = np.empty((0, H, W, 3), dtype=np.uint8)
    return full_imgs, crop_imgs, crop_pos


def _to_gpu_tensor(arr):
    x = torch.from_numpy(arr).to(DEVICE, non_blocking=True)
    return x.permute(0, 3, 1, 2).float().contiguous(memory_format=MEM_FMT)


def get_batch(imgs, idx):
    return _to_gpu_tensor(imgs[idx])


def get_train_batch(full_imgs, crop_imgs, crop_pos, b_idx, rng):
    arr = full_imgs[b_idx].copy()
    cp = crop_pos[b_idx]
    has_c = cp >= 0
    p_c = float(CFG.get('p_crop_train', 1.0))
    if has_c.any() and len(crop_imgs) > 0 and p_c > 0:
        use_c = has_c if p_c >= 1.0 else (has_c & (rng.random(len(b_idx)) < p_c))
        if use_c.any():
            arr[use_c] = crop_imgs[cp[use_c]]
    return _to_gpu_tensor(arr)
""")

# 4) GPU augmentation: parametrik + MEM_FMT uyumlu
patch("    area  = torch.empty(B, device=dev).uniform_(0.5, 1.0)",
      "    area  = torch.empty(B, device=dev).uniform_(CFG['crop_scale_min'], 1.0)")
patch("""    b = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.75, 1.25)
    c = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.75, 1.25)
    s = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
""", """    k = CFG['color_strength']
    b = torch.empty(B, 1, 1, 1, device=dev).uniform_(1 - 0.25 * k, 1 + 0.25 * k)
    c = torch.empty(B, 1, 1, 1, device=dev).uniform_(1 - 0.25 * k, 1 + 0.25 * k)
    s = torch.empty(B, 1, 1, 1, device=dev).uniform_(max(0.0, 1 - 0.2 * k), 1 + 0.2 * k)
""")
patch("""    x = (x - g) * s + g
    return x.clamp(0, 255).contiguous(memory_format=torch.channels_last)
""", """    x = (x - g) * s + g
    if CFG['gray_p'] > 0:
        gm2 = torch.rand(B, 1, 1, 1, device=dev) < CFG['gray_p']
        g = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        x = torch.where(gm2, g.expand_as(x), x)
    return x.clamp(0, 255).contiguous(memory_format=MEM_FMT)
""")

# 5) Model kurulumu (EVA-02 / ViT dynamic_img_size + hf-hub fallback + grad_checkpoint) + Dual-View predict + LP-FT/LLRD train_fold
patch("""def build_model(num_classes):
    m = timm.create_model(CFG['model_name'], pretrained=True, num_classes=num_classes,
                          drop_path_rate=CFG['drop_path_rate'])
    return m.to(DEVICE).to(memory_format=torch.channels_last)


@torch.no_grad()
def predict(model, imgs, idx, norm, tta=False):
    model.eval()
    out, bs, idx = [], CFG['batch_size'] * 2, np.asarray(idx)
    for i in range(0, len(idx), bs):
        x = norm(get_batch(imgs, idx[i:i + bs]))
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            p = model(x).float().softmax(1)
            if tta:
                p = (p + model(torch.flip(x, dims=[3])).float().softmax(1)) / 2
        out.append(p.cpu())
    return torch.cat(out).numpy()


def train_fold(fold, train_df, train_imgs, test_imgs, classes, tag):
    seed_everything(CFG['seed'] + fold)
    rng = np.random.default_rng(CFG['seed'] + fold)
    y_all = train_df['y'].values
    tr_idx = np.where(train_df['fold'] != fold)[0]
    va_idx = np.where(train_df['fold'] == fold)[0]
    bs = CFG['batch_size']

    model = build_model(len(classes))
    mean = torch.tensor(model.pretrained_cfg['mean'], device=DEVICE).view(1, 3, 1, 1) * 255
    std  = torch.tensor(model.pretrained_cfg['std'],  device=DEVICE).view(1, 3, 1, 1) * 255
    norm = lambda x: (x - mean) / std

    opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    spe = len(tr_idx) // bs
    total, warm = CFG['epochs'] * spe, CFG['warmup_epochs'] * spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))
    crit = nn.CrossEntropyLoss(label_smoothing=CFG['label_smoothing'])

    best_f1, best_state, best_ep = -1, None, -1
    for ep in range(CFG['epochs']):
        t0 = time.time(); model.train()
        tot_loss = torch.zeros((), device=DEVICE)
        perm = rng.permutation(tr_idx)
        for step in range(spe):
            b_idx = np.sort(perm[step * bs:(step + 1) * bs])
            x = norm(gpu_augment(get_batch(train_imgs, b_idx)))
            y = torch.from_numpy(y_all[b_idx]).to(DEVICE)
            with torch.autocast('cuda', dtype=AMP_DTYPE):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), CFG['grad_clip'])
            scaler.step(opt); scaler.update(); sched.step()
            tot_loss += loss.detach().float()
            if step == 49 and ep == 0:
                torch.cuda.synchronize()
                print(f'{tag} fold {fold} hız kontrolü: 50 step {time.time()-t0:.0f}s '
                      f'({50*bs/(time.time()-t0):.0f} img/s)', flush=True)
        t_train = time.time() - t0
        va_probs = predict(model, train_imgs, va_idx, norm, tta=False)
        f1 = f1_score(y_all[va_idx], va_probs.argmax(1), average='macro')
        acc = (va_probs.argmax(1) == y_all[va_idx]).mean()
        flag = ''
        if f1 > best_f1:
            best_f1, best_ep, flag = f1, ep, ' *'
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f'{tag} fold {fold} ep {ep+1:02d}/{CFG["epochs"]} | loss {tot_loss.item()/spe:.4f} '
              f'| val F1 {f1:.4f} acc {acc:.4f} | train {t_train:.0f}s ({spe*bs/t_train:.0f} img/s) '
              f'| toplam {time.time()-t0:.0f}s{flag}', flush=True)

    model.load_state_dict(best_state)
    if CFG['save_weights']:
        torch.save(best_state, f'{OUT_DIR}/{CFG["exp_name"]}_fold{fold}.pth')
    oof = predict(model, train_imgs, va_idx, norm, tta=CFG['tta'])
    tst = predict(model, test_imgs, np.arange(len(test_imgs)), norm, tta=CFG['tta'])
    f1_tta = f1_score(y_all[va_idx], oof.argmax(1), average='macro')

    os.makedirs(FOLD_DIR, exist_ok=True)
    oof_df = pd.DataFrame(oof, columns=classes)
    oof_df.insert(0, 'id', train_df['id'].values[va_idx])
    oof_df.insert(1, 'label', train_df['label'].values[va_idx])
    oof_df.insert(2, 'fold', fold)
    oof_df.to_csv(f'{FOLD_DIR}/fold{fold}_oof.csv', index=False)
    return oof_df, tst, dict(fold=fold, f1=float(f1_tta), best_epoch=best_ep + 1)
""", """def is_vit_arch(name):
    n = name.lower()
    return any(k in n for k in ('eva', 'vit', 'swin', 'beit', 'deit', 'caformer'))


def resolve_model_name(name):
    if name.startswith('hf-hub:'):
        return name
    base = name.split('/')[-1]
    avail = set(timm.list_pretrained(base.split('.')[0] + '*'))
    return base if base in avail else f'hf-hub:timm/{base}'


def build_model(num_classes, pretrained=True):
    mn = resolve_model_name(CFG['model_name'])
    kw = dict(pretrained=pretrained, num_classes=num_classes, drop_path_rate=CFG['drop_path_rate'])
    if is_vit_arch(mn):
        try:
            m = timm.create_model(mn, dynamic_img_size=True, img_size=(CFG['img_h'], CFG['img_w']), **kw)
        except TypeError:
            m = timm.create_model(mn, img_size=(CFG['img_h'], CFG['img_w']), **kw)
    else:
        m = timm.create_model(mn, **kw)

    gc = CFG.get('grad_checkpoint', 'auto')
    use_gc = (torch.cuda.get_device_properties(0).total_memory < 20 * (1024 ** 3)) if gc == 'auto' else bool(gc)
    if use_gc and hasattr(m, 'set_grad_checkpointing'):
        m.set_grad_checkpointing(True)
    return m.to(DEVICE).to(memory_format=MEM_FMT)


def get_head_param_ids(model):
    ids = set()
    if hasattr(model, 'get_classifier'):
        cls_mod = model.get_classifier()
        if isinstance(cls_mod, nn.Module):
            ids.update(id(p) for p in cls_mod.parameters())
    for n, p in model.named_parameters():
        if n.startswith(('head.', 'fc.', 'classifier.')):
            ids.add(id(p))
    assert len(ids) >= 2, f'Head parametreleri bulunamadı! ({[n for n, _ in list(model.named_parameters())[-6:]]})'
    return ids


def build_llrd_optimizer(model):
    head_ids = get_head_param_ids(model)
    n_blocks = len(model.blocks) if hasattr(model, 'blocks') else (len(model.stages) if hasattr(model, 'stages') else 0)
    has_blocks = hasattr(model, 'blocks')
    has_stages = hasattr(model, 'stages')
    groups = {}

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = (p.ndim <= 1) or name.endswith('.bias') or any(
            k in name for k in ('pos_embed', 'cls_token', 'reg_token', 'rope', 'gamma'))
        wd = 0.0 if no_wd else float(CFG['weight_decay'])

        if id(p) in head_ids:
            lr = float(CFG['head_lr'])
        elif has_blocks:
            if name.startswith('blocks.'):
                layer_id = int(name.split('.')[1]) + 1
            elif name.startswith(('patch_embed', 'cls_token', 'pos_embed', 'reg_token')):
                layer_id = 0
            else:
                layer_id = n_blocks + 1
            lr = float(CFG['lr']) * (float(CFG['llrd']) ** (n_blocks + 1 - layer_id))
        elif has_stages:
            if name.startswith('stages.'):
                layer_id = int(name.split('.')[1]) + 1
            elif name.startswith('stem.'):
                layer_id = 0
            else:
                layer_id = n_blocks + 1
            lr = float(CFG['lr']) * (float(CFG['llrd']) ** (n_blocks + 1 - layer_id))
        else:
            lr = float(CFG['lr'])

        key = (round(lr, 10), wd)
        if key not in groups:
            groups[key] = {'params': [], 'lr': lr, 'weight_decay': wd}
        groups[key]['params'].append(p)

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
    w = float(CFG.get('dual_crop_w', 0.75))
    p_dual = w * p_crop + (1.0 - w) * p_full
    return p_dual, p_crop, p_full


def _run_epoch(ep, tot_epochs, model, opt, sched, scaler, crit, tr_idx, y_all,
               full_imgs, crop_imgs, crop_pos, norm, rng, tag, fold, phase_lbl):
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
        x = norm(gpu_augment(get_train_batch(full_imgs, crop_imgs, crop_pos, b_idx, rng)))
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


def train_fold(fold, train_df, tr_full, tr_crop, tr_cpos, te_full, te_crop, te_cpos, classes, tag):
    seed_everything(CFG['seed'] + fold)
    rng = np.random.default_rng(CFG['seed'] + fold)
    y_all = train_df['y'].values
    tr_idx = np.where(train_df['fold'] != fold)[0]
    va_idx = np.where(train_df['fold'] == fold)[0]
    bs = int(CFG['batch_size'])
    ga = max(1, int(CFG.get('grad_accum', 1)))
    opt_spe = (len(tr_idx) // bs) // ga

    model = build_model(len(classes), pretrained=True)
    dcfg = timm.data.resolve_model_data_config(model)
    mean = torch.tensor(dcfg['mean'], device=DEVICE).view(1, 3, 1, 1) * 255.0
    std  = torch.tensor(dcfg['std'],  device=DEVICE).view(1, 3, 1, 1) * 255.0
    norm = lambda x: (x - mean) / std

    scaler = torch.amp.GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))
    crit = nn.CrossEntropyLoss(label_smoothing=CFG['label_smoothing'])
    best_f1, best_state, best_ep = -1.0, None, -1

    hw_ep = min(int(CFG.get('head_warmup_epochs', 0)), int(CFG['epochs']))
    p2_ep = int(CFG['epochs']) - hw_ep

    # --- AŞAMA 1: Linear-Probe Head Warmup (Omurga donuk, OOD özellik bozulmasını önler) ---
    if hw_ep > 0:
        head_ids = get_head_param_ids(model)
        for p in model.parameters():
            p.requires_grad = (id(p) in head_ids)
        head_params = [p for p in model.parameters() if p.requires_grad]
        opt_hw = torch.optim.AdamW(head_params, lr=CFG['head_warmup_lr'], weight_decay=0.0)
        tot_hw = max(1, hw_ep * opt_spe)
        warm_hw = max(1, tot_hw // 5)
        sched_hw = torch.optim.lr_scheduler.LambdaLR(
            opt_hw, lambda s: (s + 1) / warm_hw if s < warm_hw else 0.5 * (1 + math.cos(math.pi * (s - warm_hw) / max(1, tot_hw - warm_hw))))

        for ep in range(hw_ep):
            t_ep = time.time()
            loss_val, t_tr, n_img = _run_epoch(
                ep, CFG['epochs'], model, opt_hw, sched_hw, scaler, crit,
                tr_idx, y_all, tr_full, tr_crop, tr_cpos, norm, rng, tag, fold, 'LP-head')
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

    # --- AŞAMA 2: Tam Model LLRD (Layer-Wise LR Decay) Fine-Tuning ---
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
            )
        )
        for ep2 in range(p2_ep):
            ep = hw_ep + ep2
            t_ep = time.time()
            loss_val, t_tr, n_img = _run_epoch(
                ep, CFG['epochs'], model, opt, sched, scaler, crit,
                tr_idx, y_all, tr_full, tr_crop, tr_cpos, norm, rng, tag, fold, 'LLRD-FT')
            va_dual, va_crop, va_full = predict_dual(model, tr_full, tr_crop, tr_cpos, va_idx, norm, tta=False)
            f1 = f1_score(y_all[va_idx], va_dual.argmax(1), average='macro')
            f1_c = f1_score(y_all[va_idx], va_crop.argmax(1), average='macro')
            f1_f = f1_score(y_all[va_idx], va_full.argmax(1), average='macro')
            flag = ''
            if f1 > best_f1:
                best_f1, best_ep, flag = f1, ep, ' *'
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f'{tag} fold {fold} ep {ep+1:02d}/{CFG["epochs"]} [FT] | loss {loss_val:.4f} '
                  f'| val F1 dual:{f1:.4f} (crop:{f1_c:.4f} full:{f1_f:.4f}) '
                  f'| train {t_tr:.0f}s ({n_img/max(1e-3,t_tr):.0f} img/s) | top {time.time()-t_ep:.0f}s{flag}', flush=True)

    model.load_state_dict(best_state)
    if CFG['save_weights']:
        torch.save(best_state, f'{OUT_DIR}/{CFG["exp_name"]}_fold{fold}.pth')

    oof_dual, oof_crop, oof_full = predict_dual(model, tr_full, tr_crop, tr_cpos, va_idx, norm, tta=CFG['tta'])
    tst_dual, tst_crop, tst_full = predict_dual(model, te_full, te_crop, te_cpos, np.arange(len(te_full)), norm, tta=CFG['tta'])
    f1_tta  = f1_score(y_all[va_idx], oof_dual.argmax(1), average='macro')
    f1_ctta = f1_score(y_all[va_idx], oof_crop.argmax(1), average='macro')
    f1_ftta = f1_score(y_all[va_idx], oof_full.argmax(1), average='macro')

    os.makedirs(FOLD_DIR, exist_ok=True)
    for tag_sfx, arr in [('', oof_dual), ('_crop', oof_crop), ('_full', oof_full)]:
        odf = pd.DataFrame(arr, columns=classes)
        odf.insert(0, 'id', train_df['id'].values[va_idx])
        odf.insert(1, 'label', train_df['label'].values[va_idx])
        odf.insert(2, 'fold', fold)
        _atomic_csv(odf, f'{FOLD_DIR}/fold{fold}_oof{tag_sfx}.csv')

    score_d = dict(fold=fold, f1=float(f1_tta), f1_crop=float(f1_ctta), f1_full=float(f1_ftta), best_epoch=best_ep + 1)
    return (tst_dual, tst_crop, tst_full), score_d
""")

# 6) merge_outputs: Dual, Crop ve Full OOF/Test olasılıklarını atomik birleştirir
patch("""def merge_outputs(verbose=True):
    \"\"\"folds/ içindeki biten fold'ları birleştirip submission.csv vb. yazar.\"\"\"
    test_files = sorted(glob.glob(f'{FOLD_DIR}/fold*_test.csv'))
    if not test_files:
        print('Henüz biten fold yok.'); return None
    tests = [pd.read_csv(f) for f in test_files]
    classes = [c for c in tests[0].columns if c != 'id']
    test_probs = np.mean([t[classes].values for t in tests], axis=0)
    sub = pd.DataFrame({'id': tests[0]['id'], 'label': np.array(classes)[test_probs.argmax(1)]})
    _atomic_csv(sub, f'{OUT_DIR}/submission.csv')
    _atomic_csv(pd.DataFrame(test_probs, columns=classes).assign(id=tests[0]['id']), f'{OUT_DIR}/test_probs.csv')

    oof = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{FOLD_DIR}/fold*_oof.csv'))], ignore_index=True)
    _atomic_csv(oof, f'{OUT_DIR}/oof_probs.csv')
    pred = np.array(classes)[oof[classes].values.argmax(1)]
    scores = {'cfg': CFG, 'classes': classes, 'n_folds_done': len(tests),
              'oof_macro_f1': float(f1_score(oof['label'], pred, average='macro')),
              'folds': [json.load(open(f)) for f in sorted(glob.glob(f'{FOLD_DIR}/fold*_score.json'))]}
    tmp = f'{OUT_DIR}/scores.json.{os.getpid()}.tmp'
    json.dump(scores, open(tmp, 'w'), indent=2); os.replace(tmp, f'{OUT_DIR}/scores.json')
    if verbose:
        print(f'[kaydedildi] {len(tests)} fold birleşti | OOF macro F1 {scores["oof_macro_f1"]:.4f}', flush=True)
    return scores
""", """def merge_outputs(verbose=True):
    \"\"\"folds/ içindeki biten fold'ları birleştirip submission.csv, oof_probs.csv, test_probs.csv (+ crop/full) yazar.\"\"\"
    test_files = sorted(glob.glob(f'{FOLD_DIR}/fold[0-9]_test.csv'))
    if not test_files:
        print('Henüz biten fold yok.'); return None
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

    scores = {'cfg': CFG, 'classes': classes, 'n_folds_done': len(tests),
              'oof_macro_f1': oof_f1, **extra_f1,
              'folds': [json.load(open(f)) for f in sorted(glob.glob(f'{FOLD_DIR}/fold[0-9]_score.json'))]}
    tmp = f'{OUT_DIR}/scores.json.{os.getpid()}.tmp'
    with open(tmp, 'w') as fp:
        json.dump(scores, fp, indent=2)
    os.replace(tmp, f'{OUT_DIR}/scores.json')
    if verbose:
        ex_s = ' | '.join(f'{k}: {v:.4f}' for k, v in extra_f1.items())
        print(f'[kaydedildi] {len(tests)} fold birleşti | OOF macro F1 (dual): {oof_f1:.4f}' + (f' | {ex_s}' if ex_s else ''), flush=True)
    return scores
""")

# 7) __main__: MEM_FMT ayarı, Dual-View görsel yükleme, resume desteği ve atomik fold kaydı
patch("""    if args.debug:
        CFG.update(epochs=2)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if torch.cuda.get_device_capability(0)[0] >= 8:
        AMP_DTYPE = torch.bfloat16
    tag = args.tag
    print(f'{tag} başladı | {torch.cuda.get_device_name(0)} | {AMP_DTYPE} | folds {args.folds}', flush=True)

    train_df, test_df, classes = load_meta(args.debug)
    t0 = time.time()
    train_imgs = load_images(train_df['path'])
    test_imgs = load_images(test_df['path'])
    print(f'{tag} görseller yüklendi {train_imgs.shape} {test_imgs.shape} {time.time()-t0:.0f}s', flush=True)

    for fold in args.folds:
        tf = time.time()
        oof_df, tst, score = train_fold(fold, train_df, train_imgs, test_imgs, classes, tag)
        pd.DataFrame(tst, columns=classes).assign(id=test_df['id'].values)[['id'] + classes] \\
          .to_csv(f'{FOLD_DIR}/fold{fold}_test.csv', index=False)
        json.dump(score, open(f'{FOLD_DIR}/fold{fold}_score.json', 'w'))
        print(f'{tag} >>> fold {fold} bitti: val F1 (TTA) {score["f1"]:.4f}, best ep {score["best_epoch"]}, '
              f'{(time.time()-tf)/60:.1f} dk', flush=True)
        merge_outputs()
        torch.cuda.empty_cache()
    print(f'{tag} TAMAMLANDI', flush=True)""", """    if args.debug:
        CFG.update(epochs=2, head_warmup_epochs=1)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if torch.cuda.get_device_capability(0)[0] >= 8:
        AMP_DTYPE = torch.bfloat16
    MEM_FMT = torch.contiguous_format if is_vit_arch(CFG['model_name']) else torch.channels_last
    tag = args.tag
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f'{tag} başladı | {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB) | {AMP_DTYPE} | {MEM_FMT} | folds {args.folds}', flush=True)

    train_df, test_df, classes = load_meta(args.debug)
    t0 = time.time()
    tr_boxes, te_boxes = load_crop_boxes(train_df['id']), load_crop_boxes(test_df['id'])
    tr_full, tr_crop, tr_cpos = load_dual_images(train_df['path'], tr_boxes)
    te_full, te_crop, te_cpos = load_dual_images(test_df['path'], te_boxes)
    ram_mb = (tr_full.nbytes + tr_crop.nbytes + te_full.nbytes + te_crop.nbytes) / (1024 ** 2)
    print(f"{tag} görseller RAM'de ({ram_mb:.0f} MB, {time.time()-t0:.0f}s) | full: {tr_full.shape} & {te_full.shape} | "
          f"kırpılan: train {len(tr_crop)}/{len(tr_full)}, test {len(te_crop)}/{len(te_full)}", flush=True)
    print(f'{tag} CFG: ' + json.dumps({k: CFG[k] for k in [
          'exp_name', 'model_name', 'img_h', 'img_w', 'epochs', 'head_warmup_epochs',
          'batch_size', 'grad_accum', 'lr', 'head_lr', 'llrd', 'trim_banner_px',
          'p_crop_train', 'dual_crop_w', 'crop_csv']}), flush=True)

    os.makedirs(FOLD_DIR, exist_ok=True)
    for fold in args.folds:
        done_files = [f'{FOLD_DIR}/fold{fold}_oof.csv', f'{FOLD_DIR}/fold{fold}_test.csv', f'{FOLD_DIR}/fold{fold}_score.json']
        if CFG.get('resume', True) and not args.debug and all(os.path.exists(p) for p in done_files):
            sc_old = json.load(open(f'{FOLD_DIR}/fold{fold}_score.json'))
            print(f'{tag} >>> fold {fold} zaten tamamlanmış (F1={sc_old["f1"]:.4f}), atlanıyor (resume=True).', flush=True)
            merge_outputs(verbose=False)
            continue

        tf = time.time()
        (tst_dual, tst_crop, tst_full), score = train_fold(
            fold, train_df, tr_full, tr_crop, tr_cpos, te_full, te_crop, te_cpos, classes, tag)
        for tag_sfx, arr in [('', tst_dual), ('_crop', tst_crop), ('_full', tst_full)]:
            tdf = pd.DataFrame(arr, columns=classes).assign(id=test_df['id'].values)[['id'] + classes]
            _atomic_csv(tdf, f'{FOLD_DIR}/fold{fold}_test{tag_sfx}.csv')
        tmp_sc = f'{FOLD_DIR}/fold{fold}_score.json.{os.getpid()}.tmp'
        with open(tmp_sc, 'w') as fp:
            json.dump(score, fp)
        os.replace(tmp_sc, f'{FOLD_DIR}/fold{fold}_score.json')
        print(f'{tag} >>> fold {fold} bitti: val F1 dual={score["f1"]:.4f} (crop={score["f1_crop"]:.4f}, full={score["f1_full"]:.4f}), '
              f'best ep {score["best_epoch"]}, {(time.time()-tf)/60:.1f} dk', flush=True)
        merge_outputs()
        torch.cuda.empty_cache()
    print(f'{tag} TAMAMLANDI', flush=True)""")


# ---------------- COLAB NOTEBOOK HÜCRELERİ ----------------
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md("""
# SENG460 | Notebook 10 (Colab): EVA-02 iNat21 (ViT) + 2 Aşamalı Fine-Tuning (LP-FT + LLRD) + MegaDetector Dual-View

**Neden bu notebook? (Veri analizinden çıkan 4 kök sorunun çözümü):**
1. **Biyolojik Tür Ön-Eğitimi (`iNat21` – 10.000 tür, 2.7M görsel):** Mevcut 5 modelin hiçbirinin bilemediği 326 OOF görselin **%76'sı** ceylan/antilop ayrımı (`gazellegrants` ↔ `impala` / `gazellethomsons`). ImageNet-1k ön-eğitiminde Grant's ve Thomson's gazelle tek sınıftayken, `eva02_large_patch14_clip_336.merged2b_ft_inat21` bu türleri ayrı ayrı tanıyacak şekilde eğitilmiştir.
2. **Gerçek Mimari Çeşitlilik (`EVA-02 ViT` vs `ConvNeXt`):** Mevcut `0.854` ensemble'ındaki 4 modelin tamamı `ConvNeXt` (CNN). 2D RoPE + SwiGLU global self-attention kullanan EVA-02 ViT, belirsiz 567 test görselinde farklı ve tamamlayıcı bir görüş üretir.
3. **OOD-Güvenli 2 Aşamalı Fine-Tuning (LP-FT + Katman Bazlı LR Decay):**
   - **1. Epoch (Linear Probe):** Omurga dondurulur, yalnızca yeni 6 sınıflı başlık (`lr=1e-3`) ısıtılır → iNat21 özellikleri ilk gradyan şokuyla bozulmaz.
   - **2.–10. Epoch (LLRD):** Üst bloklardan alt bloklara azalan öğrenme oranı (`head 1.5e-4`, `üst blok ~3.7e-5` → `alt blok ~5e-6`) + `batch_size=16, grad_accum=2` (efektif 32).
4. **Akıllı MegaDetector Kırpma + Alt Kamera Şeridi Temizliği + Dual-View Tahmin:**
   - Drive'daki `md_v5a.json` hazır okunur (MegaDetector tekrar çalışmaz). Çoklu kutu birleşimi >%72 olup iptal edilen görsellerde ana hayvana geri düşülür (`fallback`); tam görsellerdeki alt 14px kamera/tarih şeridi kırpılır.
   - Her fold sonunda hem **kırpılmış TTA** hem **tam görsel TTA** birleştirilir (`Dual-View`), ayrıca `oof_probs.csv`, `test_probs.csv`, `submission.csv` ve **mevcut `0.854` (4'lü ensemble) ile birleştirilmiş hazır submission CSV'leri** üretilip otomatik indirilir.

**Tahmini Süre:** Colab **A100** ~25–30 dk | Colab **L4** ~45–55 dk (~9 GB VRAM). Yarıda kesilirse `FORCE_RESTART = False` iken kaldığı fold'dan devam eder.
""")

code(r'''
PRESET        = '__DEFAULT_PRESET__'   # 'exp10_eva02_inat21_md' | 'exp10b_eva02_base_md' | 'exp11_convnext_l_inat21_md'
DEBUG         = False                  # True: 2 epoch hızlı uçtan uca test
FORCE_RESTART = False                  # True: eski bitmiş fold'ları silip fold 0'dan sıfırdan başlar

PRESETS = {
    # ANA HEDEF: CLIP-2B -> iNaturalist-2021 (10.000 tür) EVA-02 Large ViT | 294x392 (21x28 patch = tam 3:4 oran, 588 token)
    'exp10_eva02_inat21_md': dict(
        exp_name='exp10_eva02_inat21_md',
        model_name='eva02_large_patch14_clip_336.merged2b_ft_inat21',
        img_h=294, img_w=392,
        epochs=10, head_warmup_epochs=1,
        batch_size=16, grad_accum=2,
        lr=4e-5, head_lr=1.5e-4, head_warmup_lr=1e-3, llrd=0.92,
        drop_path_rate=0.25, crop_scale_min=0.6,
        trim_banner_px=14, p_crop_train=0.80, dual_crop_w=0.75,
    ),
    # HIZLI YEDEK ViT: EVA-02 Base MIM | 336x448 (24x32 patch = tam 3:4 oran, L4'te ~25-30 dk)
    'exp10b_eva02_base_md': dict(
        exp_name='exp10b_eva02_base_md',
        model_name='eva02_base_patch14_448.mim_in22k_ft_in22k_in1k',
        img_h=336, img_w=448,
        epochs=11, head_warmup_epochs=1,
        batch_size=16, grad_accum=2,
        lr=6e-5, head_lr=2e-4, head_warmup_lr=1e-3, llrd=0.90,
        drop_path_rate=0.20, crop_scale_min=0.6,
        trim_banner_px=14, p_crop_train=0.80, dual_crop_w=0.75,
    ),
    # İKİNCİ iNat21 DEVİ (A100 yakalandığında sonraki adım için hazır): ConvNeXt-Large iNat21
    'exp11_convnext_l_inat21_md': dict(
        exp_name='exp11_convnext_l_inat21_md',
        model_name='convnext_large_mlp.laion2b_ft_augreg_inat21',
        img_h=288, img_w=384,
        epochs=10, head_warmup_epochs=1,
        batch_size=16, grad_accum=2,
        lr=5e-5, head_lr=1.5e-4, head_warmup_lr=1e-3, llrd=0.75,
        drop_path_rate=0.30, crop_scale_min=0.6,
        trim_banner_px=14, p_crop_train=0.80, dual_crop_w=0.75,
    ),
}

import os, glob, shutil, json, sys
from google.colab import drive
drive.mount('/content/drive')

DRIVE_DIR = '/content/drive/MyDrive/SENG460'
DATA      = '/content/data'
MD_DIR    = f'{DRIVE_DIR}/megadetector'
cfg       = dict(PRESETS[PRESET])
cfg['resume'] = not FORCE_RESTART
OUT_DIR   = f'{DRIVE_DIR}/{cfg["exp_name"]}'
for d in [OUT_DIR, DATA, MD_DIR]:
    os.makedirs(d, exist_ok=True)

print('PRESET:', PRESET, '| OUT_DIR:', OUT_DIR)
print(json.dumps(cfg, indent=2))

!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install -U timm kaggle huggingface_hub

# Eğitime başlamadan önce model adı + çözünürlük + GPU forward/backward duman testi (2 sn)
import torch, timm
_mn = cfg['model_name']
_avail = set(timm.list_pretrained(_mn.split('.')[0] + '*'))
_resolved = _mn if _mn in _avail else f'hf-hub:timm/{_mn}'
_is_vit = any(k in _resolved.lower() for k in ('eva', 'vit', 'swin', 'beit', 'deit'))
_kw = dict(pretrained=False, num_classes=6)
if _is_vit:
    _m = timm.create_model(_resolved, dynamic_img_size=True, img_size=(cfg['img_h'], cfg['img_w']), **_kw).cuda()
else:
    _m = timm.create_model(_resolved, **_kw).cuda()
_dt = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
with torch.autocast('cuda', dtype=_dt):
    _out = _m(torch.randn(2, 3, cfg['img_h'], cfg['img_w'], device='cuda'))
    _out.sum().backward()
assert _out.shape == (2, 6)
del _m, _out; torch.cuda.empty_cache()
print(f'Duman testi OK: {_resolved} | girdi ({cfg["img_h"]}x{cfg["img_w"]}) | {_dt} | timm {timm.__version__}')
''')

code(r'''
# ---- Veri İndirme: Kaggle API (Colab Secrets: KAGGLE_API_TOKEN veya KAGGLE_USERNAME/KAGGLE_KEY) + Drive yedeği ----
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
        print('Kaggle API ile seng-460 yarışma verisi indiriliyor...')
        !kaggle competitions download -c seng-460 -p /content
    else:
        raise RuntimeError('Veri bulunamadı: Colab Secrets paneline KAGGLE_API_TOKEN ekle veya MyDrive/SENG460/seng-460.zip yükle.')
    !unzip -q -o /content/seng-460.zip 'train/train/*' 'test/test/*' 'sample_submission.csv' -d {DATA}

if not glob.glob(f'{DATA}/**/train.csv', recursive=True):
    if os.path.exists(f'{DRIVE_DIR}/train.csv'):
        shutil.copy(f'{DRIVE_DIR}/train.csv', f'{DATA}/train.csv')
    elif has_api:
        print('Kaggle API ile train.csv indiriliyor...')
        !kaggle datasets download -d yusufmertyrek/train-csv -p {DATA} --unzip
    else:
        raise RuntimeError('train.csv bulunamadı!')

TRAIN_CSV  = glob.glob(f'{DATA}/**/train.csv', recursive=True)[0]
SAMPLE_SUB = f'{DATA}/sample_submission.csv'
n_tr, n_te = len(os.listdir(f'{DATA}/train/train')), len(os.listdir(f'{DATA}/test/test'))
print('TRAIN_CSV:', TRAIN_CSV, '| train imgs:', n_tr, '| test imgs:', n_te)
assert n_tr == 6000 and n_te == 1800 and os.path.exists(SAMPLE_SUB)
''')

md("""
## MegaDetector (MDv5a) Kontrolü + Akıllı Kırpma Kutuları (`crops_v2.csv`)
- `MyDrive/SENG460/megadetector/md_v5a.json` zaten varsa MegaDetector **çalışmaz** (0 sn). Yoksa ayrı virtualenv içinde bir kez üretir.
- **`crop_box_v2` yeniliği:** Birden fazla kutunun birleşimi görselin %72'sini aştığında kırpmayı tamamen iptal etmek yerine en yüksek güvenli **ana hayvan kutusuna** geri düşer (`fallback`) ve uzaktaki hayvanlar için `4.0x`'e kadar (`min_w_frac=0.25`) yakınlaştırmaya izin verir. Orijinal `crops.csv`'ye dokunmaz, `crops_v2.csv` olarak yazar.
""")

code(r'''
MD_JSON = f'{MD_DIR}/md_v5a.json'
if not os.path.exists(MD_JSON):
    import time; _t = time.time()
    print('Drive\'da md_v5a.json bulunamadı, MegaDetector bir defalık çalıştırılıyor...')
    !pip -q install virtualenv
    !virtualenv -q --system-site-packages /content/mdenv
    !/content/mdenv/bin/pip -q install megadetector
    !/content/mdenv/bin/python -m megadetector.detection.run_detector_batch MDV5A {DATA} /content/md_v5a.json --recursive --output_relative_filenames --threshold 0.05
    shutil.copy('/content/md_v5a.json', MD_JSON)
    print(f'MegaDetector tamamlandı: {(time.time()-_t)/60:.1f} dk')
else:
    print('MegaDetector çıktısı Drive\'da hazır, yeniden çalıştırılmıyor:', MD_JSON)

import numpy as np, pandas as pd
md_res = json.load(open(MD_JSON))
animal_ids = [k for k, v in md_res['detection_categories'].items() if v == 'animal']
W_ORIG, H_ORIG = 384, 288

def _box_from_dets(keep, min_w_frac, max_area, conf, n_det):
    bx = np.array([
        [d['bbox'][0] * W_ORIG, d['bbox'][1] * H_ORIG,
         (d['bbox'][0] + d['bbox'][2]) * W_ORIG, (d['bbox'][1] + d['bbox'][3]) * H_ORIG]
        for d in keep
    ])
    x0, y0, x1, y1 = bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max()
    m = 0.15 * max(x1 - x0, y1 - y0) + 8.0
    x0, y0, x1, y1 = x0 - m, y0 - m, x1 + m, y1 + m
    w = min(max(x1 - x0, (y1 - y0) * W_ORIG / H_ORIG, min_w_frac * W_ORIG), W_ORIG)
    h = w * H_ORIG / W_ORIG
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    x0 = min(max(cx - w / 2.0, 0.0), W_ORIG - w)
    y0 = min(max(cy - h / 2.0, 0.0), H_ORIG - h)
    if w * h > max_area * W_ORIG * H_ORIG:
        return None
    return dict(has_crop=1, x0=x0 / W_ORIG, y0=y0 / H_ORIG, x1=(x0 + w) / W_ORIG, y1=(y0 + h) / H_ORIG,
                md_conf=conf, n_det=n_det, zoom=W_ORIG / w)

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
    # Çoklu kutu birleşimi çok büyüdüyse kırpmayı çöpe atma -> en yüksek güvenli ana hayvana odaklan
    if len(keep) > 1:
        top_d = max(keep, key=lambda d: d['conf'])
        res_single = _box_from_dets([top_d], min_w_frac, max_area, conf, 1)
        if res_single is not None:
            return res_single
    return full

rows = []
for im in md_res['images']:
    f = im['file'].replace('\\', '/')
    dets = [d for d in (im.get('detections') or []) if d['category'] in animal_ids]
    rows.append(dict(id=os.path.splitext(os.path.basename(f))[0], split=f.split('/')[0], failure=im.get('failure'), **crop_box_v2(dets)))

crops = pd.DataFrame(rows)
assert (crops['split'] == 'train').sum() == 6000 and (crops['split'] == 'test').sum() == 1800, crops['split'].value_counts()
CROP_CSV = f'{MD_DIR}/crops_v2.csv'
crops.drop(columns=['failure']).to_csv(CROP_CSV, index=False)
cfg['crop_csv'] = CROP_CSV

tr_m = pd.read_csv(TRAIN_CSV).merge(crops, on='id')
te_m = crops[crops.split == 'test']
print(tr_m.groupby('label').agg(
    n=('id', 'size'),
    md_ge_018=('md_conf', lambda s: (s >= 0.18).mean()),
    kirpildi=('has_crop', 'mean'),
    zoom_medyan=('zoom', lambda s: s[s > 1].median())
).round(3))
print(f"\nTrain kırpılma oranı: {tr_m.has_crop.mean():.3f} ({tr_m.has_crop.sum()}/6000) | medyan zoom: {tr_m.zoom[tr_m.zoom > 1].median():.2f}x")
print(f"Test  kırpılma oranı: {te_m.has_crop.mean():.3f} ({te_m.has_crop.sum()}/1800) | medyan zoom: {te_m.zoom[te_m.zoom > 1].median():.2f}x")
''')

code("%%writefile /content/train.py\n" + src)

md("## 5-Fold Eğitim (Her fold sonunda Drive'a atomik kayıt)")

code(r'''
os.environ.update(
    TRAIN_CSV=TRAIN_CSV,
    TRAIN_DIR=f'{DATA}/train/train',
    TEST_DIR=f'{DATA}/test/test',
    SAMPLE_SUB=SAMPLE_SUB,
    OUT_DIR=OUT_DIR,
    CFG_JSON=json.dumps(cfg),
)
if FORCE_RESTART or DEBUG:
    shutil.rmtree(f'{OUT_DIR}/folds', ignore_errors=True)
flag = '--debug' if DEBUG else ''
!python -u /content/train.py --folds 0 1 2 3 4 --tag "[{PRESET}]" {flag}
''')

md("## Tekil Model Sonuçları & Sınıf Bazlı Rapor (Dual-View vs Kırpma vs Tam Görsel)")

code(r'''
import importlib
from sklearn.metrics import classification_report, confusion_matrix, f1_score
sys.path.insert(0, '/content')
import train; importlib.reload(train)
scores = train.merge_outputs()
classes = scores['classes']
print(json.dumps({k: v for k, v in scores.items() if k != 'cfg'}, indent=2))

oof = pd.read_csv(f'{OUT_DIR}/oof_probs.csv')
pred = np.array(classes)[oof[classes].values.argmax(1)]
print('\n--- Yeni Model (Dual-View) Sınıf Bazlı OOF Raporu ---')
print(classification_report(oof['label'], pred, digits=4))
print(pd.DataFrame(confusion_matrix(oof['label'], pred, labels=classes), index=classes, columns=classes))
''')

md("""
## Mevcut En İyi Çözüm (`0.854` – 4'lü Ensemble) ile Karşılaştırma, Karar Tablosu ve CSV Çıktıları
- Drive üzerindeki mevcut deneyleri (`exp01`, `exp03`, `exp07`, `exp08`) otomatik bulur, **`0.854` referansını (`ens4`)** kurar ve bu yeni modeli ekleyerek **fold-fold tutarlılığı** + **`0.854`'ten kaç test görselinin değiştiğini** hesaplar.
- Üretilen tüm submission CSV'leri `sample_submission.csv` ile birebir ID sırası/format kontrolünden geçirilir, Drive'a kaydedilir ve önerilen CSV'ler doğrudan bilgisayarına indirilir.
""")

code(r'''
ss = pd.read_csv(SAMPLE_SUB)
tr_gt = pd.read_csv(TRAIN_CSV)
C = np.array(classes)
c2i = {c: i for i, c in enumerate(classes)}
y_true = tr_gt['label'].map(c2i).values

def _find_exp_dir(candidates):
    for name in candidates:
        p = f'{DRIVE_DIR}/{name}'
        if os.path.exists(f'{p}/oof_probs.csv') and os.path.exists(f'{p}/test_probs.csv'):
            return p
    return None

EXP_MAP = {
    'exp01': _find_exp_dir(['exp01_convnext_small', 'exp01']),
    'exp03': _find_exp_dir(['exp03_convnext_s_pl', 'exp03']),
    'exp07': _find_exp_dir(['exp07_convnext_b_clip', 'exp07']),
    'exp08': _find_exp_dir(['exp08_md_crop', 'exp08']),
}
print('Drive\'da bulunan mevcut deneyler:', {k: os.path.basename(v) if v else None for k, v in EXP_MAP.items()})

def _load_pair(d, sfx=''):
    odf = pd.read_csv(f'{d}/oof_probs{sfx}.csv').set_index('id').loc[tr_gt['id']]
    tdf = pd.read_csv(f'{d}/test_probs{sfx}.csv').set_index('id').loc[ss['id']]
    assert odf[classes].notna().all().all() and tdf[classes].notna().all().all()
    return odf[classes].values, tdf[classes].values, odf['fold'].values

O_new, T_new, folds = _load_pair(OUT_DIR, '')
O_new_crop, T_new_crop, _ = _load_pair(OUT_DIR, '_crop') if os.path.exists(f'{OUT_DIR}/oof_probs_crop.csv') else (O_new, T_new, folds)

def save_verified_sub(probs, filename):
    sub_df = pd.DataFrame({'id': ss['id'].values, 'label': C[probs.argmax(1)]})
    assert len(sub_df) == 1800, f'Satır sayısı hatalı: {len(sub_df)}'
    assert (sub_df['id'].values == ss['id'].values).all(), 'ID sırası sample_submission ile uyuşmuyor!'
    assert sub_df['label'].isin(classes).all() and sub_df['label'].notna().all(), 'Geçersiz sınıf etiketi!'
    out_p = f'{OUT_DIR}/{filename}'
    sub_df.to_csv(out_p, index=False)
    shutil.copy(out_p, f'/content/{filename}')
    return out_p, sub_df

# 1) Tekil model CSV
save_verified_sub(T_new, f'submission_{cfg["exp_name"]}_single.csv')

avail_O, avail_T = {}, {}
for k, d in EXP_MAP.items():
    if d is not None:
        avail_O[k], avail_T[k], _ = _load_pair(d)

f1_fn = lambda P: f1_score(y_true, P.argmax(1), average='macro')
print(f'\nYeni model ({cfg["exp_name"]}) Tekil OOF Macro F1: Dual={f1_fn(O_new):.4f} | Sadece-Kırpma={f1_fn(O_new_crop):.4f}')

download_list = [f'{OUT_DIR}/submission.csv']

if {'exp01', 'exp03', 'exp07', 'exp08'}.issubset(avail_O.keys()):
    O_ref = (avail_O['exp01'] + avail_O['exp03'] + avail_O['exp07'] + avail_O['exp08']) / 4.0
    T_ref = (avail_T['exp01'] + avail_T['exp03'] + avail_T['exp07'] + avail_T['exp08']) / 4.0
    # 0.854 referans dosyasını Drive'a da yedekle
    save_verified_sub(T_ref, 'submission_ref_ens4_0854.csv')

    O_full_grp = (avail_O['exp01'] + avail_O['exp03'] + avail_O['exp07']) / 3.0
    T_full_grp = (avail_T['exp01'] + avail_T['exp03'] + avail_T['exp07']) / 3.0

    candidates = {
        'ens5_equal_dual (01+03+07+08 + yeni[Dual] eşit)': (
            (avail_O['exp01'] + avail_O['exp03'] + avail_O['exp07'] + avail_O['exp08'] + O_new) / 5.0,
            (avail_T['exp01'] + avail_T['exp03'] + avail_T['exp07'] + avail_T['exp08'] + T_new) / 5.0,
            'submission_ens5_equal.csv',
        ),
        'ens5_equal_crop (01+03+07+08 + yeni[Crop] eşit)': (
            (avail_O['exp01'] + avail_O['exp03'] + avail_O['exp07'] + avail_O['exp08'] + O_new_crop) / 5.0,
            (avail_T['exp01'] + avail_T['exp03'] + avail_T['exp07'] + avail_T['exp08'] + T_new_crop) / 5.0,
            'submission_ens5_equal_crop.csv',
        ),
        'ens5_eva_boost (01+03+07+08 + 2x yeni[Dual])': (
            (avail_O['exp01'] + avail_O['exp03'] + avail_O['exp07'] + avail_O['exp08'] + 2.0 * O_new) / 6.0,
            (avail_T['exp01'] + avail_T['exp03'] + avail_T['exp07'] + avail_T['exp08'] + 2.0 * T_new) / 6.0,
            'submission_ens5_eva_boost.csv',
        ),
        'ens_balanced (0.40*Tam[01,03,07] + 0.25*exp08 + 0.35*yeni[Dual])': (
            0.40 * O_full_grp + 0.25 * avail_O['exp08'] + 0.35 * O_new,
            0.40 * T_full_grp + 0.25 * avail_T['exp08'] + 0.35 * T_new,
            'submission_ens_view_balanced.csv',
        ),
        'ens_balanced_crop (0.45*Tam[01,03,07] + 0.22*exp08 + 0.33*yeni[Crop])': (
            0.45 * O_full_grp + 0.22 * avail_O['exp08'] + 0.33 * O_new_crop,
            0.45 * T_full_grp + 0.22 * avail_T['exp08'] + 0.33 * T_new_crop,
            'submission_ens_view_balanced_crop.csv',
        ),
        'ens_geom5 (log-olasılık geometrik ortalama 5\'li Dual)': (
            np.exp((np.log(np.clip(avail_O['exp01'], 1e-6, 1)) + np.log(np.clip(avail_O['exp03'], 1e-6, 1)) +
                    np.log(np.clip(avail_O['exp07'], 1e-6, 1)) + np.log(np.clip(avail_O['exp08'], 1e-6, 1)) +
                    np.log(np.clip(O_new, 1e-6, 1))) / 5.0),
            np.exp((np.log(np.clip(avail_T['exp01'], 1e-6, 1)) + np.log(np.clip(avail_T['exp03'], 1e-6, 1)) +
                    np.log(np.clip(avail_T['exp07'], 1e-6, 1)) + np.log(np.clip(avail_T['exp08'], 1e-6, 1)) +
                    np.log(np.clip(T_new, 1e-6, 1))) / 5.0),
            'submission_ens5_geom.csv',
        ),
        'ens_core3 (exp01 + exp08 + yeni[Dual] eşit)': (
            (avail_O['exp01'] + avail_O['exp08'] + O_new) / 3.0,
            (avail_T['exp01'] + avail_T['exp08'] + T_new) / 3.0,
            'submission_ens_core3.csv',
        ),
    }

    ref_f1 = f1_fn(O_ref)
    ref_folds = [f1_score(y_true[folds == k], O_ref[folds == k].argmax(1), average='macro') for k in range(5)]
    print(f'\nReferans 4\'lü Ensemble (LB 0.854) OOF Macro F1: {ref_f1:.4f} | Foldlar: {[round(x, 4) for x in ref_folds]}')
    print('-' * 118)

    best_key, best_score, best_file, best_wins, best_diff = None, -1.0, None, 0, 0
    for title, (Po, Pt, fn) in candidates.items():
        sc = f1_fn(Po)
        f_sc = [f1_score(y_true[folds == k], Po[folds == k].argmax(1), average='macro') for k in range(5)]
        wins = sum(a > b for a, b in zip(f_sc, ref_folds))
        diff_0854 = int((Pt.argmax(1) != T_ref.argmax(1)).sum())
        out_p, sub_df = save_verified_sub(Pt, fn)
        print(f'{title:68s} | OOF: {sc:.4f} ({sc - ref_f1:+.4f}) | Fold: {wins}/5 | Fark: {diff_0854:3d} görsel')
        if sc > best_score:
            best_score, best_key, best_file, best_wins, best_diff = sc, title, out_p, wins, diff_0854

    print('-' * 118)
    print(f'>>> OOF EN İYİ ADAY: {best_key} -> OOF {best_score:.4f} ({best_score - ref_f1:+.4f}) | Fold: {best_wins}/5 | 0.854\'ten fark: {best_diff} görsel')
    if best_score > ref_f1 and best_wins >= 4 and best_diff >= 25:
        print('>>> KARAR ÖNERİSİ: GÜÇLÜ ADAY (YÜKLE!) – Hem OOF ve fold tutarlılığı yüksek hem de 0.854\'ten anlamlı sayıda test görselinde ayrışıyor.')
    elif best_score > ref_f1 and best_diff >= 15:
        print('>>> KARAR ÖNERİSİ: İYİ ADAY (YÜKLENEBİLİR) – OOF artışı var ve yeterli test görseli değişmiş.')
    else:
        print('>>> KARAR ÖNERİSİ: DİKKAT – Test farkı <15 görsel veya OOF artışı sınırlı; günlük 3 hakkı idareli kullan.')
    rec_path = f'{OUT_DIR}/submission_RECOMMENDED.csv'
    shutil.copy(best_file, rec_path)
    shutil.copy(best_file, '/content/submission_RECOMMENDED.csv')
    download_list = [rec_path, f'{OUT_DIR}/submission_ens5_equal.csv', f'{OUT_DIR}/submission_ens_view_balanced.csv']
elif 'exp01' in avail_O:
    # Drive'da sadece bir kısım deney varsa mevcut olanların hepsiyle eşit ensemble kur
    keys = sorted(avail_O.keys())
    Po = (sum(avail_O[k] for k in keys) + O_new) / (len(keys) + 1)
    Pt = (sum(avail_T[k] for k in keys) + T_new) / (len(keys) + 1)
    out_p, _ = save_verified_sub(Pt, 'submission_ens_available.csv')
    print(f'Mevcut deneylerle ({keys} + yeni) OOF F1: {f1_fn(Po):.4f} -> {out_p}')
    download_list = [out_p, f'{OUT_DIR}/submission.csv']

print('\nOUT_DIR içindeki tüm dosyalar:', sorted(os.listdir(OUT_DIR)))
''')

code(r'''
# Hazır CSV çıktılarını doğrudan bilgisayara indir
from google.colab import files
for p in dict.fromkeys(download_list):
    if os.path.exists(p):
        print('İndiriliyor:', p)
        files.download(p)
''')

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
for c in nb["cells"]:
    c["source"] = c["source"].replace('__DEFAULT_PRESET__', DEFAULT_PRESET).splitlines(keepends=True)

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Notebook üretildi:", out_path)
