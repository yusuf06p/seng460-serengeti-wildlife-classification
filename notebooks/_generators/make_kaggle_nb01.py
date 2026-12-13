import json, sys

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# SENG460 – Serengeti 6 sınıf | Notebook 01: ConvNeXt-Small baseline (5-fold)

- Metrik: **macro F1**. Model: `convnext_small.fb_in22k_ft_in1k_384`, 288×384, AMP, GPU augmentation.
- **İki GPU paralel:** her T4 ayrı bir süreçte farklı fold'ları eğitir (GPU0: fold 0,2,4 – GPU1: fold 1,3).
  DataParallel kullanılmıyor (Kaggle T4 x2'de çok yavaştı).
- Her fold bitince `/kaggle/working` güncellenir: `submission.csv`, `oof_probs.csv`, `test_probs.csv`, `scores.json`, `folds/`.

**Ayarlar:** Accelerator = **GPU T4 x2**, Internet = ON. Kalıcı çıktı için *Save Version → Save & Run All (Commit)*.
""")

code(r'''
%%writefile /kaggle/working/train.py
import os, glob, time, json, math, random, argparse
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import timm

CFG = dict(
    exp_name        = 'exp01_convnext_small',
    model_name      = 'convnext_small.fb_in22k_ft_in1k_384',
    img_h           = 288,
    img_w           = 384,
    n_folds         = 5,
    epochs          = 12,
    batch_size      = 32,
    lr              = 1e-4,
    weight_decay    = 0.05,
    warmup_epochs   = 1,
    label_smoothing = 0.1,
    drop_path_rate  = 0.2,
    grad_clip       = 1.0,
    seed            = 42,
    tta             = True,    # orijinal + yatay flip ortalaması
    save_weights    = False,   # True: fold ağırlıklarını .pth kaydeder (~200MB/fold)
)

TRAIN_CSV = '/kaggle/input/datasets/yusufmertyrek/train-csv/train.csv'
TRAIN_DIR = '/kaggle/input/competitions/seng-460/train/train'
TEST_DIR  = '/kaggle/input/competitions/seng-460/test/test'
OUT_DIR   = '/kaggle/working'
FOLD_DIR  = f'{OUT_DIR}/folds'
DEVICE    = 'cuda'


def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_meta(debug=False):
    train_df = pd.read_csv(TRAIN_CSV)
    classes = sorted(train_df['label'].unique())
    train_df['y'] = train_df['label'].map({c: i for i, c in enumerate(classes)})
    train_df['path'] = TRAIN_DIR + '/' + train_df['id'] + '.jpg'

    ss_files = glob.glob('/kaggle/input/competitions/seng-460/sample_submission.csv') or \
               glob.glob('/kaggle/input/**/sample_submission.csv', recursive=True)
    test_files = {f[:-4] for f in os.listdir(TEST_DIR) if f.endswith('.jpg')}
    if ss_files and set(pd.read_csv(ss_files[0])['id']) == test_files:
        test_df = pd.read_csv(ss_files[0])[['id']]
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


def load_images(paths):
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


def gpu_augment(x):
    # her görsel için ayrı: RandomResizedCrop (alan 0.5-1) + yatay flip + parlaklık/kontrast/doygunluk
    B = x.shape[0]; dev = x.device
    area  = torch.empty(B, device=dev).uniform_(0.5, 1.0)
    ratio = torch.exp(torch.empty(B, device=dev).uniform_(math.log(0.87), math.log(1.15)))
    sx = torch.sqrt(area * ratio).clamp(max=1.0)
    sy = torch.sqrt(area / ratio).clamp(max=1.0)
    tx = (torch.rand(B, device=dev) * 2 - 1) * (1 - sx)
    ty = (torch.rand(B, device=dev) * 2 - 1) * (1 - sy)
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = sx * flip; theta[:, 0, 2] = tx
    theta[:, 1, 1] = sy;        theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)
    b = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.75, 1.25)
    c = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.75, 1.25)
    s = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
    x = x * b
    gm = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).mean((2, 3), keepdim=True)
    x = (x - gm) * c + gm
    g = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    x = (x - g) * s + g
    return x.clamp(0, 255).contiguous(memory_format=torch.channels_last)


def build_model(num_classes):
    m = timm.create_model(CFG['model_name'], pretrained=True, num_classes=num_classes,
                          drop_path_rate=CFG['drop_path_rate'])
    return m.to(DEVICE).to(memory_format=torch.channels_last)


@torch.no_grad()
def predict(model, imgs, idx, norm, tta=False):
    model.eval()
    out, bs, idx = [], CFG['batch_size'] * 2, np.asarray(idx)
    for i in range(0, len(idx), bs):
        x = norm(get_batch(imgs, idx[i:i + bs]))
        with torch.autocast('cuda', dtype=torch.float16):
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
    scaler = torch.amp.GradScaler('cuda')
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
            with torch.autocast('cuda', dtype=torch.float16):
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


def _atomic_csv(df, path):
    tmp = f'{path}.{os.getpid()}.tmp'
    df.to_csv(tmp, index=False); os.replace(tmp, path)


def merge_outputs(verbose=True):
    """folds/ içindeki biten fold'ları birleştirip submission.csv vb. yazar."""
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


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', nargs='+', type=int, required=True)
    ap.add_argument('--tag', default='[GPU]')
    ap.add_argument('--debug', action='store_true')
    args = ap.parse_args()
    if args.debug:
        CFG.update(epochs=2)
    torch.backends.cudnn.benchmark = True
    tag = args.tag
    print(f'{tag} başladı | {torch.cuda.get_device_name(0)} | folds {args.folds}', flush=True)

    train_df, test_df, classes = load_meta(args.debug)
    t0 = time.time()
    train_imgs = load_images(train_df['path'])
    test_imgs = load_images(test_df['path'])
    print(f'{tag} görseller yüklendi {train_imgs.shape} {test_imgs.shape} {time.time()-t0:.0f}s', flush=True)

    for fold in args.folds:
        tf = time.time()
        oof_df, tst, score = train_fold(fold, train_df, train_imgs, test_imgs, classes, tag)
        pd.DataFrame(tst, columns=classes).assign(id=test_df['id'].values)[['id'] + classes] \
          .to_csv(f'{FOLD_DIR}/fold{fold}_test.csv', index=False)
        json.dump(score, open(f'{FOLD_DIR}/fold{fold}_score.json', 'w'))
        print(f'{tag} >>> fold {fold} bitti: val F1 (TTA) {score["f1"]:.4f}, best ep {score["best_epoch"]}, '
              f'{(time.time()-tf)/60:.1f} dk', flush=True)
        merge_outputs()
        torch.cuda.empty_cache()
    print(f'{tag} TAMAMLANDI', flush=True)
''')

md("## Başlat (iki GPU'da paralel)")

code(r'''
import os, sys, time, subprocess, shutil, torch, timm
DEBUG = False   # True: küçük veri, 2 epoch -> pipeline testi (birkaç dk)

assert torch.cuda.is_available(), 'GPU yok! Accelerator -> GPU T4 x2'
n_gpu = torch.cuda.device_count()
print('torch', torch.__version__, '| timm', timm.__version__, '| GPUs:', [torch.cuda.get_device_name(i) for i in range(n_gpu)])
for p in ['/kaggle/input/datasets/yusufmertyrek/train-csv/train.csv',
          '/kaggle/input/competitions/seng-460/train/train',
          '/kaggle/input/competitions/seng-460/test/test']:
    assert os.path.exists(p), f'Yol yok: {p}'

shutil.rmtree('/kaggle/working/folds', ignore_errors=True)   # eski çalıştırmanın fold dosyalarını temizle

# Ağırlıkları bir kez burada indir (iki süreç aynı anda indirmeye çalışmasın)
sys.path.insert(0, '/kaggle/working')
import importlib, train; importlib.reload(train)
try:
    timm.create_model(train.CFG['model_name'], pretrained=True)
except Exception as e:
    raise RuntimeError('Ön-eğitimli ağırlık indirilemedi -> Settings: Internet ON') from e

fold_groups = [[0, 2, 4], [1, 3]] if n_gpu >= 2 else [[0, 1, 2, 3, 4]]
procs = []
for g, folds in enumerate(fold_groups):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
    cmd = [sys.executable, '-u', '/kaggle/working/train.py', '--folds', *map(str, folds), '--tag', f'[GPU{g}]']
    if DEBUG: cmd.append('--debug')
    log = open(f'/kaggle/working/log_gpu{g}.txt', 'w')
    procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd='/kaggle/working'), log, g))

# İzleme: loglardaki yeni satırları her 30 sn'de bir buraya yaz
pos = {g: 0 for _, _, g in procs}
T0 = time.time()
def flush_logs():
    for _, _, g in procs:
        with open(f'/kaggle/working/log_gpu{g}.txt') as f:
            f.seek(pos[g]); new = f.read(); pos[g] = f.tell()
        if new.strip():
            print(new.rstrip(), flush=True)
try:
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(30); flush_logs()
    flush_logs()
except KeyboardInterrupt:
    for p, _, _ in procs: p.kill()
    print('Durduruldu, süreçler kapatıldı.')
    raise
for p, log, g in procs:
    log.close()
    print(f'GPU{g} çıkış kodu: {p.returncode}')
print(f'Toplam süre: {(time.time()-T0)/60:.1f} dk')
assert all(p.returncode == 0 for p, _, _ in procs), 'Bir süreç hata verdi, yukarıdaki log\'a bak.'
''')

md("## Sonuçlar")

code(r'''
import json, numpy as np, pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
scores = train.merge_outputs()
print(json.dumps({k: v for k, v in scores.items() if k != 'cfg'}, indent=1))

oof = pd.read_csv('/kaggle/working/oof_probs.csv')
classes = scores['classes']
pred = np.array(classes)[oof[classes].values.argmax(1)]
print(classification_report(oof['label'], pred, digits=4))
print(pd.DataFrame(confusion_matrix(oof['label'], pred, labels=classes), index=classes, columns=classes))
''')

code(r'''
sub = pd.read_csv('/kaggle/working/submission.csv')
assert sub['label'].isin(classes).all()
print(sub.shape); print(sub['label'].value_counts()); display(sub.head())
print(sorted(os.listdir('/kaggle/working')))
from IPython.display import FileLink
FileLink('submission.csv')
''')

nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("ok")
