"""Notebook 12 (Colab): EVA-02 Large iNat21 @ Native 294x392 (Kanıtlanmış 0.881 Şampiyon Omurgası)
+ Kamera-Kümeli StratifiedGroupKFold(5) (Sıfır Kamera Sızıntısı / %100 Yabancı Kamera Val)
+ Top-2 Epoch Checkpoint Soup (SWA, 0 Ek Süre) + Arka Plan Eğitimi (Kısmi Fold Destekli).

Neden bu tasarım? (12-13/14 Adli Analiz Sonucu):
- exp11 (ConvNeXt-L @ 336x448 -> LB 0.809) ve exp12 (ViT-L @ 336x448 -> geo50 LB 0.858) deneyleri iki şeyi kanıtladı:
  1) 384x288 kaynak görseli (özellikle 4x kırpma sonrası) 336x448'e büyütmek has_crop=1 hayvan diliminde 6/6 sınıfta OOF'u düşürdü
     ve yabancı test kameralarında OOD kaybı yarattı.
  2) StratifiedKFold aynı kameradan gelen kareleri train/val arasında paylaştırdığı için kamera ezberini gizledi.
- Testte tek başına 0.881 (geom75 ile 0.882) aldığı kanıtlanmış TEK model EVA-02 Large iNat21 @ native 294x392'dir
  (yabancı kameralarda 0.9042 ile #1).
- Bu notebook EVA-02 Large @ 294x392'yi:
  (a) 32x24 sahne parmak izi kümelerine dayalı StratifiedGroupKFold(5, seed=2026) ile %100 yabancı kamera doğrulamasında eğitir,
  (b) Fold içindeki en iyi 2 epoch ağırlığını birleştirerek (Checkpoint Soup: 0.60*best1 + 0.40*best2) tek-epoch gürültüsünü siler,
  (c) 9 epoch (1 LP + 8 FT) ile A100'de ~73-75 dakikada tamamlanır (arka plan Popen + kısmi fold güvenli).
  (d) Üretilen tüm submission dosyalarına benzersiz SUB_14DEC_NB12_*.csv isimleri verir (Downloads karışmasını %100 önler).

Kullanım:
  python notebooks/_generators/make_colab_nb12.py notebooks/_generators/train_colab_base.py notebooks/12_eva02_camgkf_soup_colab.ipynb
"""
import json, sys

base_path = sys.argv[1]
out_path = sys.argv[2]
DEFAULT_PRESET = sys.argv[3] if len(sys.argv) > 3 else 'exp13_eva02_camgkf_soup'
src = open(base_path, encoding='utf-8').read()


def patch(old, new, count=1):
    global src
    assert src.count(old) == count, (old[:70], src.count(old))
    src = src.replace(old, new)


# 0) StratifiedGroupKFold importu
patch("from sklearn.model_selection import StratifiedKFold",
      "from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold")

# 1) CFG: Kamera-Kümeli GroupKFold, Top-2 Checkpoint Soup, 2 aşamalı LP-FT + LLRD, Dual-View
patch("""    tta             = True,    # orijinal + yatay flip ortalaması
    save_weights    = False,   # True: fold ağırlıklarını .pth kaydeder (~200MB/fold)
)
""", """    tta                = True,        # orijinal + yatay flip ortalaması
    save_weights       = True,        # True: CSV'ler yazıldıktan sonra fold ağırlıklarını fp16 .pth kaydeder
    grad_accum         = 2,           # efektif batch = batch_size * grad_accum
    grad_checkpoint    = 'auto',      # 'auto': <20GB VRAM GPU'da açar, L4/A100'de hız için kapalı tutar
    head_warmup_epochs = 1,           # Aşama 1 (LP): omurga donuk, sadece yeni head ısıtılır
    head_warmup_lr     = 1e-3,        # Aşama 1 head öğrenme oranı
    head_lr            = 1.5e-4,      # Aşama 2 head öğrenme oranı
    llrd               = 0.92,        # Aşama 2 katman bazlı LR çarpımı
    min_lr_ratio       = 0.05,        # Cosine takvim alt sınırı
    crop_scale_min     = 0.6,         # RandomResizedCrop alan alt sınırı
    color_strength     = 1.0,         # parlaklık/kontrast/doygunluk çarpanı
    gray_p             = 0.0,         # rastgele gri tonlama olasılığı
    crop_csv           = '',          # MegaDetector kırpma kutuları CSV yolu
    trim_banner_px     = 14,          # tam görsellerde alttaki 14px kamera marka/tarih şeridini kırp
    p_crop_train       = 0.72,        # eğitimde has_crop=1 görsellerde kırpılmış görüntüyü seçme olasılığı
    dual_crop_w        = 0.72,        # val/test Dual-View kırpma ağırlığı (lineer, exp10 ile uyumlu)
    fold_mode          = 'cam_group', # 'cam_group': 32x24 sahne kümeleriyle StratifiedGroupKFold | 'stratified'
    cam_sim_thr        = 0.945,       # aynı kamera arka planı eşiği (zincirleme olmayan merkez kümeleme)
    use_soup           = True,        # True: en iyi 2 FT epoch ağırlığının 0.60/0.40 ortalamasını (Checkpoint Soup) dener
    resume             = True,        # True: ayar + satır sayısı tutan bitmiş fold'ları atlar
)
CFG.update(json.loads(os.environ.get('CFG_JSON', '{}')))   # notebook'taki PRESET buradan gelir
""")

# 2) Bellek düzeni
patch("AMP_DTYPE = torch.float16   # __main__ içinde GPU'ya göre ayarlanır\n",
      "AMP_DTYPE = torch.float16   # __main__ içinde GPU'ya göre ayarlanır\n"
      "MEM_FMT   = torch.contiguous_format\n")

# 3) Görsel yükleme + Kamera-Kümeli StratifiedGroupKFold fonksiyonu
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
    \"\"\"Hem tam görselleri (alt 14px kamera şeridi kırpılmış) hem de has_crop=1 kırpılmış görselleri RAM'e yükler.\"\"\"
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


def build_camera_group_folds(train_df, tr_full, tag=''):
    \"\"\"32x24 sahne parmak iziyle aynı kamera arka planlarını kümelendirip StratifiedGroupKFold(5) üretir.
    Zincirleme (single-linkage chaining) olmaması için deterministik merkez (centroid) kümeleme kullanır.\"\"\"
    cache_p = f'{OUT_DIR}/folds_assignment.csv'
    if CFG.get('resume', True) and os.path.exists(cache_p):
        fa = pd.read_csv(cache_p).set_index('id')
        if len(fa) == len(train_df) and set(fa.index) == set(train_df['id']):
            folds = fa.loc[train_df['id'], 'fold'].values.astype(np.int32)
            n_grp = int(fa['cam_group'].nunique())
            print(f'{tag} Kamera-Kümeli fold ataması diskten yüklendi ({n_grp} sahne kümesi) | fold boyutları: {np.bincount(folds).tolist()}', flush=True)
            return folds

    vecs = []
    for i in range(0, len(tr_full), 1000):
        x = torch.from_numpy(tr_full[i:i + 1000]).to(DEVICE).permute(0, 3, 1, 2).float()
        thumb = F.adaptive_avg_pool2d(x, (24, 32)).reshape(len(x), -1)
        thumb = thumb - thumb.mean(dim=1, keepdim=True)
        thumb = thumb / (thumb.norm(dim=1, keepdim=True) + 1e-8)
        vecs.append(thumb)
    V = torch.cat(vecs, dim=0)
    S = (V @ V.T).cpu().numpy()
    del V, vecs

    thr = float(CFG.get('cam_sim_thr', 0.945))
    N = len(train_df)
    groups = np.full(N, -1, dtype=np.int32)
    cid = 0
    for i in range(N):
        if groups[i] >= 0:
            continue
        cand = np.where((groups < 0) & (S[i] >= thr))[0]
        if len(cand) > 120:
            cand = cand[np.argsort(-S[i, cand])[:120]]
        groups[cand] = cid
        cid += 1

    y = train_df['y'].values
    sgkf = StratifiedGroupKFold(n_splits=int(CFG['n_folds']), shuffle=True, random_state=int(CFG['seed']))
    folds = np.full(N, -1, dtype=np.int32)
    for f, (_, va) in enumerate(sgkf.split(np.zeros(N), y, groups)):
        folds[va] = f

    counts = np.bincount(folds, minlength=int(CFG['n_folds'])).tolist()
    assert min(counts) >= 950 and max(counts) <= 1450, f'Dengesiz grup fold dağılımı: {counts}'

    # Kalan çapraz-fold maksimum benzerliği raporla
    S_cross = S.copy()
    for f in range(int(CFG['n_folds'])):
        m = (folds == f)
        S_cross[np.ix_(m, m)] = -1.0
    leak97 = float((S_cross.max(axis=1) >= 0.97).mean())
    os.makedirs(OUT_DIR, exist_ok=True)
    _atomic_csv(pd.DataFrame({'id': train_df['id'].values, 'fold': folds, 'cam_group': groups}), cache_p)
    print(f'{tag} Kamera-Kümeli StratifiedGroupKFold hazır: {cid} sahne kümesi (thr={thr}) | '
          f'fold boyutları: {counts} | çapraz-fold sim>=0.97 oranı: {leak97:.3f}', flush=True)
    return folds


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

# 5) Model kurulumu + LP-FT/LLRD + Top-2 Checkpoint Soup (SWA) + Lineer Dual-View predict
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


def cfg_signature():
    keys = ['model_name', 'img_h', 'img_w', 'epochs', 'lr', 'llrd', 'dual_crop_w', 'fold_mode', 'seed', 'crop_csv']
    return {k: CFG[k] for k in keys}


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
    if not ids:
        for n, p in model.named_parameters():
            if n.startswith(('head.fc.', 'fc.', 'classifier.')) or n in ('head.weight', 'head.bias'):
                ids.add(id(p))
    assert len(ids) >= 2, f'Sınıflandırıcı parametreleri bulunamadı! ({[n for n, _ in list(model.named_parameters())[-6:]]})'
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
            elif name.startswith(('patch_embed', 'cls_token', 'pos_embed', 'reg_token', 'norm_pre')):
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
    w = float(CFG.get('dual_crop_w', 0.72))
    # exp10 (LB 0.881) ile birebir aynı kanıtlanmış lineer Dual-View birleşim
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
    seed_everything(CFG['seed'] + fold * 17)
    rng = np.random.default_rng(CFG['seed'] + fold * 17)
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
    top_ft_ckpts = []  # [(f1, ep, state_dict_cpu), ...] en fazla 2 adet (Checkpoint Soup için)

    hw_ep = min(int(CFG.get('head_warmup_epochs', 0)), int(CFG['epochs']))
    p2_ep = int(CFG['epochs']) - hw_ep

    # --- AŞAMA 1: Linear-Probe Head Warmup ---
    if hw_ep > 0:
        head_ids = get_head_param_ids(model)
        for p in model.parameters():
            p.requires_grad = (id(p) in head_ids)
        head_params = [p for p in model.parameters() if p.requires_grad]
        n_hp = sum(p.numel() for p in head_params)
        if fold == 0:
            print(f'{tag} LP başlık parametreleri: {len(head_params)} tensör ({n_hp:,} param)', flush=True)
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

    # --- AŞAMA 2: Tam Model LLRD Fine-Tuning + Top-2 Checkpoint Soup ---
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
            print(f'{tag} fold {fold} [Checkpoint Soup atlandı] soup={f1_soup:.4f} < best1(ep{ep_a+1})={f1_a:.4f}', flush=True)
    del top_ft_ckpts

    model.load_state_dict(best_state)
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

    score_d = dict(
        fold=fold, f1=float(f1_tta), f1_crop=float(f1_ctta), f1_full=float(f1_ftta),
        best_epoch=best_ep + 1, used_soup=used_soup, n_val=int(len(va_idx)), cfg_sig=cfg_signature(),
    )
    return (tst_dual, tst_crop, tst_full), score_d, best_state
""")

# 6) merge_outputs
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

# 7) __main__: Kamera-Kümeli GroupKFold entegrasyonu, sıkı resume kontrolü, güvenli fp16 ağırlık kaydı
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
        CFG.update(epochs=2, head_warmup_epochs=1, save_weights=False)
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

    if CFG.get('fold_mode', 'stratified') == 'cam_group' and not args.debug:
        train_df['fold'] = build_camera_group_folds(train_df, tr_full, tag=tag)

    print(f'{tag} CFG: ' + json.dumps({k: CFG[k] for k in [
          'exp_name', 'model_name', 'img_h', 'img_w', 'epochs', 'head_warmup_epochs',
          'batch_size', 'grad_accum', 'lr', 'head_lr', 'llrd', 'fold_mode', 'cam_sim_thr',
          'use_soup', 'seed', 'p_crop_train', 'dual_crop_w']}), flush=True)

    os.makedirs(FOLD_DIR, exist_ok=True)
    cur_sig = cfg_signature()
    for fold in args.folds:
        oof_f = f'{FOLD_DIR}/fold{fold}_oof.csv'
        tst_f = f'{FOLD_DIR}/fold{fold}_test.csv'
        sc_f  = f'{FOLD_DIR}/fold{fold}_score.json'
        if CFG.get('resume', True) and not args.debug and all(os.path.exists(p) for p in [oof_f, tst_f, sc_f]):
            sc_old = json.load(open(sc_f))
            exp_va_n = int((train_df['fold'] == fold).sum())
            got_va_n = len(pd.read_csv(oof_f))
            got_te_n = len(pd.read_csv(tst_f))
            if got_va_n != exp_va_n or got_te_n != len(test_df):
                raise RuntimeError(
                    f'Fold {fold} satır sayısı uyuşmuyor (oof {got_va_n}!={exp_va_n} veya test {got_te_n}!={len(test_df)}). '
                    f'FORCE_RESTART = True yapıp sıfırdan başlat!'
                )
            if sc_old.get('cfg_sig') != cur_sig:
                raise RuntimeError(
                    f'Fold {fold} farklı ayarlarla eğitilmiş! Eski: {sc_old.get("cfg_sig")} | Yeni: {cur_sig}. '
                    f'FORCE_RESTART = True yap!'
                )
            print(f'{tag} >>> fold {fold} doğrulandı ve zaten tamamlanmış (F1={sc_old["f1"]:.4f}), atlanıyor.', flush=True)
            merge_outputs(verbose=False)
            continue

        tf = time.time()
        (tst_dual, tst_crop, tst_full), score, best_state = train_fold(
            fold, train_df, tr_full, tr_crop, tr_cpos, te_full, te_crop, te_cpos, classes, tag)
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
                import shutil as _sh
                free_gb = _sh.disk_usage(OUT_DIR).free / (1024 ** 3)
                if free_gb > 2.0:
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
    print(f'{tag} TAMAMLANDI', flush=True)""")


# ---------------- COLAB NOTEBOOK HÜCRELERİ ----------------
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md("""
# SENG460 | Notebook 12 (Colab): `EVA-02 Large iNat21 @ Native 294×392` + Kamera-Kümeli `StratifiedGroupKFold(5)` + Checkpoint Soup

**Neden bu notebook? (`exp11` ve `exp12` sonrası kesinleşen 3 kanıta dayalı şampiyonluk hamlesi):**
1. **Yapay `336×448` Büyütme Yok — Kanıtlanmış `294×392` Native Ölçek & Kanıtlanmış `EVA-02 Large iNat21` Omurgası:**
   - Testte tek başına **`0.881`** (`geom75` ile **`0.882`**) alan ve yabancı kameralarda (`sim < 0.90`) **`0.9042`** ile 1. çıkan tek mimari `EVA-02 Large iNat21 @ 294×392`'dir.
2. **Kamera-Kümeli `StratifiedGroupKFold(5)` (`seed=2026`, Sıfır Kamera Sızıntısı):**
   - Önceki modellerdeki `StratifiedKFold` aynı kameradan gelen kareleri hem train hem val'e koyuyordu (`sim >= 0.97` oranı %25.6). Bu notebook `32×24` sahne parmak iziyle aynı kamera arka planlarını tek grupta kilitler (çapraz-fold `sim >= 0.97` oranı ~`0.000`!). Her fold en iyi checkpoint'ini **%100 yabancı kameralar** üzerinde seçer.
3. **Top-2 Epoch Checkpoint Soup (`0.60×best1 + 0.40×best2`, 0 Ek Süre):**
   - Tek bir epoch'un anlık dalgalanması yerine fold içindeki en iyi 2 epoch'un ağırlıklarını ortalayarak sınırda `gazellegrants ↔ impala/thomsons` kararlarını stabilize eder.
4. **Benzersiz Dosya İsimleri (`SUB_14DEC_NB12_*.csv`) + Kısmi Fold Sigortası:**
   - `Downloads` klasöründe `(1) / (3)` isim çakışması yaşanmaması için tüm submission dosyaları benzersiz adlandırılır. Arka plan (`Popen`) mimarisi sayesinde gerekirse 3–4 fold bittiğinde bile eğitimi durdurmadan ara ensemble CSV'si alınabilir.

**Ölçülmüş Gerçek A100 Süresi:**
- `exp13_eva02_camgkf_soup` (`294×392`, 9 epoch = 1 LP + 8 FT): **A100 ~73–75 dk** (~14.8 dk/fold)
- `exp14_vitl_native294_camgkf` (2. preset, `294×392`, 9 epoch): **A100 ~37–40 dk** (~7.6 dk/fold)
""")

code(r'''
PRESET        = '__DEFAULT_PRESET__'   # 'exp13_eva02_camgkf_soup' | 'exp14_vitl_native294_camgkf'
DEBUG         = False                  # True: ayrı _debug klasöründe SADECE Fold 0 (2 epoch hızlı test)
FORCE_RESTART = False                  # True: eski fold dosyalarını silip sıfırdan başlar

PRESETS = {
    # ANA HEDEF: Kanıtlanmış 0.881 EVA-02 Large iNat21 @ Native 294x392 + Kamera-Kümeli GroupKFold + Top-2 Soup (A100 ~74 dk)
    'exp13_eva02_camgkf_soup': dict(
        exp_name='exp13_eva02_camgkf_soup',
        model_name='eva02_large_patch14_clip_336.merged2b_ft_inat21',
        img_h=294, img_w=392,
        epochs=9, head_warmup_epochs=1,
        batch_size=16, grad_accum=2,
        lr=4e-5, head_lr=1.5e-4, head_warmup_lr=1e-3, llrd=0.92,
        drop_path_rate=0.25, crop_scale_min=0.6,
        trim_banner_px=14, p_crop_train=0.72, dual_crop_w=0.72,
        fold_mode='cam_group', cam_sim_thr=0.945, use_soup=True, seed=2026,
        save_weights=True,
    ),
    # HIZLI YEDEK PRESET: DataComp-XL ViT-Large iNat21 @ Native 294x392 (336x448 büyütme hatası giderilmiş, A100 ~38 dk)
    'exp14_vitl_native294_camgkf': dict(
        exp_name='exp14_vitl_native294_camgkf',
        model_name='vit_large_patch14_clip_336.datacompxl_ft_augreg_inat21',
        img_h=294, img_w=392,
        epochs=9, head_warmup_epochs=1,
        batch_size=16, grad_accum=2,
        lr=4e-5, head_lr=1.5e-4, head_warmup_lr=1e-3, llrd=0.92,
        drop_path_rate=0.25, crop_scale_min=0.6,
        trim_banner_px=14, p_crop_train=0.72, dual_crop_w=0.72,
        fold_mode='cam_group', cam_sim_thr=0.945, use_soup=True, seed=2026,
        save_weights=True,
    ),
}

import os, glob, shutil, json, sys, time, subprocess
from google.colab import drive
drive.mount('/content/drive')

DRIVE_DIR = '/content/drive/MyDrive/SENG460'
DATA      = '/content/data'
MD_DIR    = f'{DRIVE_DIR}/megadetector'
cfg       = dict(PRESETS[PRESET])
cfg['resume'] = not FORCE_RESTART
OUT_DIR   = f'{DRIVE_DIR}/{cfg["exp_name"]}' + ('_debug' if DEBUG else '')
for d in [OUT_DIR, DATA, MD_DIR]:
    os.makedirs(d, exist_ok=True)

print('PRESET:', PRESET, '| DEBUG:', DEBUG, '| OUT_DIR:', OUT_DIR)
print(json.dumps(cfg, indent=2))

!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install -U timm kaggle huggingface_hub

# Model adı + 294x392 çözünürlük + get_classifier() + GPU forward/backward duman testi
import torch, timm
_mn = cfg['model_name']
_avail = set(timm.list_pretrained(_mn.split('.')[0] + '*'))
_resolved = _mn if _mn in _avail else f'hf-hub:timm/{_mn}'
_m = timm.create_model(_resolved, pretrained=False, num_classes=6, dynamic_img_size=True, img_size=(cfg['img_h'], cfg['img_w'])).cuda()
_cls = _m.get_classifier()
_cls_n = sum(p.numel() for p in _cls.parameters()) if isinstance(_cls, torch.nn.Module) else 0
_dt = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
with torch.autocast('cuda', dtype=_dt):
    _out = _m(torch.randn(2, 3, cfg['img_h'], cfg['img_w'], device='cuda'))
    _out.sum().backward()
assert _out.shape == (2, 6) and 1000 < _cls_n < 50000
del _m, _out; torch.cuda.empty_cache()
print(f'Duman testi OK: {_resolved} | ({cfg["img_h"]}x{cfg["img_w"]}) | head={_cls_n:,} param | {_dt} | timm {timm.__version__}')
''')

code(r'''
# ---- Veri İndirme: Kaggle API (Colab Secrets) veya Drive yedeği ----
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
        raise RuntimeError('Veri yok: Secrets\'a KAGGLE_API_TOKEN ekle veya MyDrive/SENG460/seng-460.zip yükle.')
    !unzip -q -o /content/seng-460.zip 'train/train/*' 'test/test/*' 'sample_submission.csv' -d {DATA}

if not glob.glob(f'{DATA}/**/train.csv', recursive=True):
    if os.path.exists(f'{DRIVE_DIR}/train.csv'):
        shutil.copy(f'{DRIVE_DIR}/train.csv', f'{DATA}/train.csv')
    elif has_api:
        !kaggle datasets download -d yusufmertyrek/train-csv -p {DATA} --unzip
    else:
        raise RuntimeError('train.csv bulunamadı!')

TRAIN_CSV  = glob.glob(f'{DATA}/**/train.csv', recursive=True)[0]
SAMPLE_SUB = f'{DATA}/sample_submission.csv'
n_tr, n_te = len(os.listdir(f'{DATA}/train/train')), len(os.listdir(f'{DATA}/test/test'))
print('TRAIN_CSV:', TRAIN_CSV, '| train:', n_tr, '| test:', n_te)
assert n_tr == 6000 and n_te == 1800 and os.path.exists(SAMPLE_SUB)
''')

md("## MegaDetector `crops_v2.csv` Kontrolü (Drive'da Hazır, 0 sn)")

code(r'''
import numpy as np, pandas as pd
CROP_CSV = f'{MD_DIR}/crops_v2.csv'
MD_JSON  = f'{MD_DIR}/md_v5a.json'

if os.path.exists(CROP_CSV):
    crops = pd.read_csv(CROP_CSV)
    assert len(crops) == 7800, f'crops_v2.csv beklenmeyen satır: {len(crops)}'
    print(f'crops_v2.csv Drive\'da hazır ({len(crops)} satır, train kırpma: {crops[crops.split=="train"].has_crop.mean():.3f})')
else:
    assert os.path.exists(MD_JSON), f'Ne crops_v2.csv ne md_v5a.json var: {MD_DIR}'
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
        if w * h > max_area * W_ORIG * H_ORIG: return None
        return dict(has_crop=1, x0=x0/W_ORIG, y0=y0/H_ORIG, x1=(x0+w)/W_ORIG, y1=(y0+h)/H_ORIG, md_conf=conf, n_det=n_det, zoom=W_ORIG/w)
    def crop_box_v2(dets, thr=0.18, thr_lo=0.08, min_w_frac=0.25, max_area=0.72):
        conf = max([d['conf'] for d in dets], default=0.0)
        keep = [d for d in dets if d['conf'] >= thr]
        if not keep and conf >= thr_lo: keep = [max(dets, key=lambda d: d['conf'])]
        full = dict(has_crop=0, x0=0.0, y0=0.0, x1=1.0, y1=1.0, md_conf=conf, n_det=len(keep), zoom=1.0)
        if not keep: return full
        res = _box_from_dets(keep, min_w_frac, max_area, conf, len(keep))
        if res is not None: return res
        if len(keep) > 1:
            res_s = _box_from_dets([max(keep, key=lambda d: d['conf'])], min_w_frac, max_area, conf, 1)
            if res_s is not None: return res_s
        return full
    rows = []
    for im in md_res['images']:
        f = im['file'].replace('\\', '/')
        dets = [d for d in (im.get('detections') or []) if d['category'] in animal_ids]
        rows.append(dict(id=os.path.splitext(os.path.basename(f))[0], split=f.split('/')[0], **crop_box_v2(dets)))
    crops = pd.DataFrame(rows)
    crops.to_csv(CROP_CSV, index=False)
    print('crops_v2.csv oluşturuldu:', CROP_CSV)

cfg['crop_csv'] = CROP_CSV
''')

code("%%writefile /content/train.py\n" + src)

md("""
## Arka Plan Eğitimi Başlatma & Canlı İzleme
- **Hücre A (Başlat):** Eğitimi `start_new_session=True` ile arka planda başlatır.
- **Hücre B (İzle):** Logu canlı ekrana basar (`Run all` akışı bozulmaz). Saat `02:18`'e yaklaşırsa ve henüz 4 fold bitmişse Hücre B'yi durdurup aşağıdaki Ensemble hücresini 4 fold ile çalıştırarak hemen CSV indirebilirsin; 5. fold arkada kesilmeden tamamlanır!
""")

code(r'''
# ---- Hücre A: Eğitimi arka planda başlat ----
PID_FILE  = '/content/train_nb12.pid'
LOG_FILE  = '/content/train_nb12.log'
EXIT_FILE = '/content/train_nb12.exitcode'

def _is_pid_alive(pid):
    try:
        os.kill(pid, 0)
        st = open(f'/proc/{pid}/stat').read().split()[2]
        return st != 'Z'
    except Exception:
        return False

running_pid = None
if os.path.exists(PID_FILE):
    try:
        _p = int(open(PID_FILE).read().strip())
        if _is_pid_alive(_p):
            running_pid = _p
    except Exception:
        pass

os.environ.update(
    TRAIN_CSV=TRAIN_CSV,
    TRAIN_DIR=f'{DATA}/train/train',
    TEST_DIR=f'{DATA}/test/test',
    SAMPLE_SUB=SAMPLE_SUB,
    OUT_DIR=OUT_DIR,
    CFG_JSON=json.dumps(cfg),
)

if running_pid is not None:
    print(f'Eğitim arka planda zaten çalışıyor (PID {running_pid}), yeniden başlatılmadı. Log: {LOG_FILE}')
else:
    if FORCE_RESTART or DEBUG:
        shutil.rmtree(f'{OUT_DIR}/folds', ignore_errors=True)
        if os.path.exists(f'{OUT_DIR}/folds_assignment.csv'):
            os.remove(f'{OUT_DIR}/folds_assignment.csv')
    for f_rm in [LOG_FILE, EXIT_FILE]:
        if os.path.exists(f_rm):
            os.remove(f_rm)
    folds_arg = ['0'] if DEBUG else ['0', '1', '2', '3', '4']
    cmd = [sys.executable, '-u', '/content/train.py', '--folds', *folds_arg, '--tag', f'[{PRESET}]']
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
    print(f'Arka plan eğitimi başlatıldı | PID: {proc.pid} | folds: {folds_arg} | OUT_DIR: {OUT_DIR}')
''')

code(r'''
# ---- Hücre B: Canlı log izleyicisi (Durdurulursa eğitim arka planda devam eder!) ----
pid = int(open(PID_FILE).read().strip())
pos = 0
print(f'Log izleniyor (PID {pid})... Ara kontrol için bu hücreyi durdurabilirsin, eğitim kesilmez.\n' + '-'*80)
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
                lf.seek(pos); tail = lf.read()
                if tail: print(tail, end='', flush=True)
            rc = int(open(EXIT_FILE).read().strip())
            if rc != 0:
                raise RuntimeError(f'train.py hata koduyla sonlandı: exit_code={rc}')
            print('\n' + '-'*80 + '\nEğitim başarıyla TAMAMLANDI (exit_code=0).')
            break
        if not _is_pid_alive(pid):
            if os.path.exists(LOG_FILE):
                with open(LOG_FILE, 'r', encoding='utf-8', errors='replace') as lf:
                    lf.seek(pos); tail = lf.read()
                    if tail: print(tail, end='', flush=True)
            raise RuntimeError(f'Eğitim süreci (PID {pid}) çıkış kodu yazmadan durdu! Logu kontrol et.')
        time.sleep(2.0)
except KeyboardInterrupt:
    print(f'\n[İzleme durduruldu] Arka plan eğitimi (PID {pid}) ÇALIŞMAYA DEVAM EDİYOR: alive={_is_pid_alive(pid)}')
''')

md("## Tekil Model Sonuçları (%100 Yabancı Kamera OOF Raporu)")

code(r'''
import importlib
from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss
sys.path.insert(0, '/content')
import train; importlib.reload(train)
scores = train.merge_outputs()
assert scores is not None, 'Henüz biten fold yok; en az 1 fold tamamlanmasını bekle.'
classes = scores['classes']
print(json.dumps({k: v for k, v in scores.items() if k != 'cfg'}, indent=2))

oof = pd.read_csv(f'{OUT_DIR}/oof_probs.csv')
pred = np.array(classes)[oof[classes].values.argmax(1)]
print(f'\n--- {cfg["exp_name"]} ({scores["n_folds_done"]} kamera-gruplu fold, {len(oof)} OOF görsel) Sınıf Raporu ---')
print(classification_report(oof['label'], pred, digits=4))
print(pd.DataFrame(confusion_matrix(oof['label'], pred, labels=classes), index=classes, columns=classes))
''')

md("""
## Benzersiz İsimli (`SUB_14DEC_NB12_*.csv`) Şampiyon Ensemble Üretimi (0% `336×448` Kırpma Kirliliği!)
- **`exp10` (5-Fold Stratified EVA-02 @ 294×392, LB `0.881`)** + **`exp13` (5-Fold Camera-GroupKFold Soup EVA-02 @ 294×392)** = **10 Modelli Saf Native `294×392` EVA-02 Omurgası!**
- Kırpılmış hayvanlarda zarar verdiği kanıtlanan `336×448` kırpma tahminleri (`exp11` ve `exp12_crop`) **kesinlikle dahil edilmez**; yalnızca opsiyonel mikro-katkı olarak `%12 exp12_full` (büyütülmemiş tam görsel) ayrıca değerlendirilir.
""")

code(r'''
if DEBUG:
    print('DEBUG modu tamamlandı! DEBUG = False yapıp 5-fold gerçek eğitime geçebilirsin.')
    download_list = []
else:
    ss = pd.read_csv(SAMPLE_SUB)
    tr_gt = pd.read_csv(TRAIN_CSV)
    C = np.array(classes)
    c2i = {c: i for i, c in enumerate(classes)}

    def _find_exp_dir(candidates):
        for name in candidates:
            p = f'{DRIVE_DIR}/{name}'
            if os.path.exists(f'{p}/oof_probs.csv') and os.path.exists(f'{p}/test_probs.csv'):
                return p
        return None

    def _geo_blend(A, B, w):
        P = np.exp(w * np.log(np.clip(A, 1e-6, 1.0)) + (1.0 - w) * np.log(np.clip(B, 1e-6, 1.0)))
        return P / P.sum(axis=1, keepdims=True)

    def _load_subset(d, done_ids, sfx=''):
        odf = pd.read_csv(f'{d}/oof_probs{sfx}.csv').set_index('id').loc[done_ids]
        tdf = pd.read_csv(f'{d}/test_probs{sfx}.csv').set_index('id').loc[ss['id']]
        assert odf[classes].notna().all().all() and tdf[classes].notna().all().all()
        return odf[classes].values, tdf[classes].values, odf['fold'].values

    oof_new_df = pd.read_csv(f'{OUT_DIR}/oof_probs.csv')
    done_ids = oof_new_df['id'].values
    done_folds = sorted(oof_new_df['fold'].unique().tolist())
    n_done = len(done_folds)
    y_sub = tr_gt.set_index('id').loc[done_ids, 'label'].map(c2i).values

    # exp10 ile tutarlı kanıtlanmış Dual-View olasılıkları
    O_new, T_new, folds = _load_subset(OUT_DIR, done_ids, '')

    def save_verified_sub(probs, filename):
        sub_df = pd.DataFrame({'id': ss['id'].values, 'label': C[probs.argmax(1)]})
        assert len(sub_df) == 1800 and (sub_df['id'].values == ss['id'].values).all()
        assert sub_df['label'].isin(classes).all() and sub_df['label'].notna().all()
        out_p = f'{OUT_DIR}/{filename}'
        sub_df.to_csv(out_p, index=False)
        shutil.copy(out_p, f'/content/{filename}')
        return out_p

    sfx_tag = '' if n_done == 5 else f'_{n_done}fold'
    p_single = save_verified_sub(T_new, f'SUB_14DEC_NB12_SINGLE_{cfg["exp_name"]}{sfx_tag}.csv')

    EXP_DIRS = {
        'exp01': _find_exp_dir(['exp01_convnext_small', 'exp01']),
        'exp03': _find_exp_dir(['exp03_convnext_s_pl', 'exp03']),
        'exp07': _find_exp_dir(['exp07_convnext_b_clip', 'exp07']),
        'exp08': _find_exp_dir(['exp08_md_crop', 'exp08']),
        'exp10': _find_exp_dir(['exp10_eva02_inat21_md', 'exp10']),
        'exp12': _find_exp_dir(['exp12_vit_l_datacompxl_inat21_md', 'exp12']),
    }
    print(f'Değerlendirme kapsamı: {n_done} kamera-gruplu fold ({len(done_ids)} OOF görsel)')
    print('Drive\'da bulunan modeller:', {k: os.path.basename(v) if v else None for k, v in EXP_DIRS.items()})

    f1_fn = lambda P: f1_score(y_sub, P.argmax(1), average='macro')
    ll_fn = lambda P: log_loss(y_sub, np.clip(P, 1e-6, 1.0))
    fold_scores = lambda P: [f1_score(y_sub[folds == k], P[folds == k].argmax(1), average='macro') for k in done_folds]

    download_list = [p_single]

    if EXP_DIRS['exp10'] is not None:
        O10, T10, _ = _load_subset(EXP_DIRS['exp10'], done_ids, '')
        f1_10 = f1_fn(O10); f1_new = f1_fn(O_new)
        ff_10 = fold_scores(O10)
        err_corr = float(np.corrcoef((O10.argmax(1) != y_sub).astype(float), (O_new.argmax(1) != y_sub).astype(float))[0, 1])
        print(f'\nAynı {len(done_ids)} görselde -> exp10 (Stratified OOF): {f1_10:.4f} (LL {ll_fn(O10):.4f}) | '
              f'{cfg["exp_name"]} (%100 Yabancı-Kamera GroupKFold OOF!): {f1_new:.4f} (LL {ll_fn(O_new):.4f})')
        print(f'Not: exp13 GroupKFold ile sıfır kamera sızıntısında ölçüldüğü için ham OOF\'unun Stratified exp10\'dan ~0.005-0.010 düşük görünmesi doğaldır!')
        print(f'exp10 <-> {cfg["exp_name"]} OOF hata korelasyonu: {err_corr:.3f} | Test farkı: {(T10.argmax(1) != T_new.argmax(1)).sum()} görsel')

        has_ens4 = all(EXP_DIRS[k] is not None for k in ['exp01', 'exp03', 'exp07', 'exp08'])
        if has_ens4:
            O_ens4 = sum(_load_subset(EXP_DIRS[k], done_ids)[0] for k in ['exp01', 'exp03', 'exp07', 'exp08']) / 4.0
            T_ens4 = sum(_load_subset(EXP_DIRS[k], done_ids)[1] for k in ['exp01', 'exp03', 'exp07', 'exp08']) / 4.0
            O_g75 = _geo_blend(O10, O_ens4, 0.75)
            T_g75 = _geo_blend(T10, T_ens4, 0.75)
            f1_g75 = f1_fn(O_g75); ff_g75 = fold_scores(O_g75)
            print(f'Mevcut LB Şampiyonu (geom75 = 0.882) aynı görsellerde OOF: {f1_g75:.4f} (LL {ll_fn(O_g75):.4f})')
        else:
            O_g75, T_g75, f1_g75, ff_g75 = O10, T10, f1_10, ff_10

        # 10-model saf native 294x392 EVA-02 birleşimleri (55/45 ve 50/50)
        O_eva10_50, T_eva10_50 = _geo_blend(O10, O_new, 0.50), _geo_blend(T10, T_new, 0.50)
        O_eva10_55, T_eva10_55 = _geo_blend(O10, O_new, 0.55), _geo_blend(T10, T_new, 0.55)

        cands = {
            'HAK1_ANA_ADAY (0.78*EVA10model + 0.22*ens4, %100 Native)': (
                _geo_blend(O_eva10_55, O_ens4, 0.78) if has_ens4 else O_eva10_55,
                _geo_blend(T_eva10_55, T_ens4, 0.78) if has_ens4 else T_eva10_55,
                f'SUB_14DEC_NB12_1_MAIN_eva10x_ens4{sfx_tag}.csv',
            ),
            'HAK2_SAF_EVA10 (0.50*exp10 + 0.50*exp13, Saf 10-Model EVA-02)': (
                O_eva10_50, T_eva10_50,
                f'SUB_14DEC_NB12_2_PURE_eva10x{sfx_tag}.csv',
            ),
            'KONSERVATIF (0.75*EVA10model_50_50 + 0.25*ens4)': (
                _geo_blend(O_eva10_50, O_ens4, 0.75) if has_ens4 else O_eva10_50,
                _geo_blend(T_eva10_50, T_ens4, 0.75) if has_ens4 else T_eva10_50,
                f'SUB_14DEC_NB12_3_CONS_eva10x_g75style{sfx_tag}.csv',
            ),
        }
        if EXP_DIRS['exp12'] is not None and os.path.exists(f"{EXP_DIRS['exp12']}/oof_probs_full.csv") and has_ens4:
            O12f, T12f, _ = _load_subset(EXP_DIRS['exp12'], done_ids, '_full')
            O_tmp = _geo_blend(O_eva10_55, O12f, 0.70 / 0.82)
            T_tmp = _geo_blend(T_eva10_55, T12f, 0.70 / 0.82)
            cands['MIKRO_HIBRIT (0.70*EVA10model + 0.12*exp12_full + 0.18*ens4)'] = (
                _geo_blend(O_tmp, O_ens4, 0.82),
                _geo_blend(T_tmp, T_ens4, 0.82),
                f'SUB_14DEC_NB12_4_HYBRID_eva10x_12full12_ens4{sfx_tag}.csv',
            )

        print('-' * 124)
        for name, (Po, Pt, fn) in cands.items():
            sc = f1_fn(Po); ll = ll_fn(Po)
            ff = fold_scores(Po)
            w10 = sum(a > b for a, b in zip(ff, ff_10))
            wg75 = sum(a > b for a, b in zip(ff, ff_g75))
            d_g75 = int((Pt.argmax(1) != T_g75.argmax(1)).sum())
            d_10  = int((Pt.argmax(1) != T10.argmax(1)).sum())
            out_p = save_verified_sub(Pt, fn)
            download_list.append(out_p)
            print(f'{name:60s} | OOF:{sc:.4f} ({sc-f1_g75:+.4f}) | LL:{ll:.4f} | vs10:{w10}/{n_done} vsG75:{wg75}/{n_done} | diffG75:{d_g75:3d} diff10:{d_10:3d}')
        print('-' * 124)

    print('\nOUT_DIR dosyaları:', sorted(os.listdir(OUT_DIR)))
''')

code(r'''
# Benzersiz isimli hazır CSV çıktılarını bilgisayara indir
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
print("Notebook 12 üretildi:", out_path)
