"""Notebook 03 (Colab): ConvNeXt + pseudo-labeling, PRESET ile deney seçimi.
Kullanım: python make_colab_nb03.py <base_train_py> <out.ipynb>
<base_train_py> = 01 Colab notebook'undaki train.py kaynağı.
"""
import json, sys

base_path, out_path = sys.argv[1], sys.argv[2]
VARIANT = sys.argv[3] if len(sys.argv) > 3 else "03"   # "03" = orijinal PL notebook, "07" = CLIP preset + model kontrolü
src = open(base_path, encoding='utf-8').read()

def patch(old, new, count=1):
    global src
    assert src.count(old) == count, (old[:60], src.count(old))
    src = src.replace(old, new)

# --- CFG: yeni alanlar + ortam değişkeninden override ---
patch("""    save_weights    = False,   # True: fold ağırlıklarını .pth kaydeder (~200MB/fold)
)
""", """    save_weights    = False,   # True: fold ağırlıklarını .pth kaydeder (~200MB/fold)
    # augmentation gücü
    crop_scale_min  = 0.5,     # RandomResizedCrop alan alt sınırı
    color_strength  = 1.0,     # parlaklık/kontrast/doygunluk aralığı çarpanı
    gray_p          = 0.0,     # rastgele gri tonlama olasılığı
    # pseudo-labeling
    pseudo_csv      = '',      # test_probs.csv yolu (boş = kapalı)
    pseudo_thr      = 0.9,     # bu güvenin üstündeki test tahminleri eğitime eklenir
)
CFG.update(json.loads(os.environ.get('CFG_JSON', '{}')))   # notebook'taki PRESET buradan gelir
""")

# --- GPU augmentation: parametrik ---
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
    return x.clamp(0, 255).contiguous(memory_format=torch.channels_last)
""")

# --- train_fold: train + pseudo havuzu ---
patch("""def train_fold(fold, train_df, train_imgs, test_imgs, classes, tag):
    seed_everything(CFG['seed'] + fold)
    rng = np.random.default_rng(CFG['seed'] + fold)
    y_all = train_df['y'].values
    tr_idx = np.where(train_df['fold'] != fold)[0]
""", """def train_fold(fold, train_df, pool_imgs, pool_y, test_imgs, classes, tag, extra_idx):
    # pool_imgs = [train görselleri (ilk len(train_df)) ; pseudo-etiketli test görselleri]
    seed_everything(CFG['seed'] + fold)
    rng = np.random.default_rng(CFG['seed'] + fold)
    train_imgs = pool_imgs            # val indeksleri ilk len(train_df) satırda, sıra aynı
    y_all = pool_y
    tr_idx = np.concatenate([np.where(train_df['fold'] != fold)[0], extra_idx]).astype(np.int64)
""")
patch("    oof_df.insert(1, 'label', train_df['label'].values[va_idx])",
      "    oof_df.insert(1, 'label', train_df['label'].values[va_idx])  # val sadece gerçek train")

# --- main: pseudo havuzunu kur ---
patch("""    print(f'{tag} görseller yüklendi {train_imgs.shape} {test_imgs.shape} {time.time()-t0:.0f}s', flush=True)
""", """    print(f'{tag} görseller yüklendi {train_imgs.shape} {test_imgs.shape} {time.time()-t0:.0f}s', flush=True)
    print(f'{tag} CFG: ' + json.dumps({k: CFG[k] for k in ['exp_name', 'model_name', 'img_h', 'img_w', 'epochs', 'lr',
          'crop_scale_min', 'color_strength', 'gray_p', 'pseudo_csv', 'pseudo_thr']}), flush=True)

    pool_imgs, pool_y, extra_idx = build_pool(train_df, test_df, train_imgs, test_imgs, classes, tag)
""")
patch("def train_fold(fold, train_df, pool_imgs, pool_y,", """def build_pool(train_df, test_df, train_imgs, test_imgs, classes, tag=''):
    # train görselleri + (varsa) güveni pseudo_thr üstündeki test görselleri
    pool_imgs, pool_y, extra_idx = train_imgs, train_df['y'].values, np.array([], dtype=np.int64)
    if CFG['pseudo_csv']:
        ps = test_df[['id']].merge(pd.read_csv(CFG['pseudo_csv']), on='id', how='left')
        assert ps[classes].notna().all().all(), 'pseudo_csv test id ile eslesmedi'
        P = ps[classes].values
        sel = np.where(P.max(1) >= CFG['pseudo_thr'])[0]
        pool_imgs = np.concatenate([train_imgs, test_imgs[sel]])
        pool_y = np.concatenate([train_df['y'].values, P[sel].argmax(1)])
        extra_idx = len(train_imgs) + np.arange(len(sel))
        cnt = np.bincount(P[sel].argmax(1), minlength=len(classes))
        print(f'{tag} pseudo-label: {len(sel)} test görseli eklendi (eşik {CFG["pseudo_thr"]}) | '
              + ', '.join(f'{c}={n}' for c, n in zip(classes, cnt)), flush=True)
    return pool_imgs, pool_y, extra_idx


def train_fold(fold, train_df, pool_imgs, pool_y,""")
patch("        oof_df, tst, score = train_fold(fold, train_df, train_imgs, test_imgs, classes, tag)",
      "        oof_df, tst, score = train_fold(fold, train_df, pool_imgs, pool_y, test_imgs, classes, tag, extra_idx)")

# ---------------- notebook ----------------
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# SENG460 | Notebook 03 (Colab): ConvNeXt + pseudo-labeling

**Neden:** Test seti train'den belirgin farklı sahnelerden geliyor (adversarial AUC 0.815). exp01'in testte
çok emin olduğu tahminleri (p ≥ 0.9 → ~1233 görsel) eğitime ekleyerek modele test sahnelerini gösteriyoruz.
Validation her fold'da **sadece gerçek train** görselleri → OOF exp01 ile karşılaştırılabilir
(not: pseudo-label'lar exp01'in tüm fold modellerinden geldiği için OOF hafif iyimser olabilir; asıl hakem LB).

**Kullanım:** Aşağıdaki ilk kod hücresinde `PRESET` seç → *Runtime → Run all* (A100).
| PRESET | ne değişiyor | süre (A100) |
|---|---|---|
| `exp03_pl` | exp01 + pseudo-label (tek değişiklik) | ~25 dk |
| `exp04_pl_strongaug` | + güçlü augmentation (crop 0.25–1, renk ×1.6, %15 gri ton) | ~25 dk |
| `exp05_base_pl` | ConvNeXt-**Base** + pseudo-label | ~45–50 dk (tahmin) |
| `exp06_pl2` | 2. tur: pseudo-label'ları exp03'ün tahminlerinden al | ~25 dk |
| `exp07_clip_b` | **CLIP (LAION-2B) ön-eğitimli ConvNeXt-Base**, PL yok – dağılım kaymasına dayanıklılık | ~30–35 dk (tahmin) |

Çıktılar Drive'a: `MyDrive/SENG460/<exp_name>/` (her fold sonunda güncellenir). Sonda exp01 ile ensemble da üretilir.
""")

code(r'''
PRESET = 'exp07_clip_b' # 'exp03_pl' | 'exp04_pl_strongaug' | 'exp05_base_pl' | 'exp06_pl2' | 'exp07_clip_b'
DEBUG  = False          # True: 2 epoch hızlı test

PRESETS = {
    'exp03_pl':           dict(exp_name='exp03_convnext_s_pl',      pseudo_src='exp01_convnext_small', pseudo_thr=0.9),
    'exp04_pl_strongaug': dict(exp_name='exp04_convnext_s_pl_saug', pseudo_src='exp01_convnext_small', pseudo_thr=0.9,
                               crop_scale_min=0.25, color_strength=1.6, gray_p=0.15),
    'exp05_base_pl':      dict(exp_name='exp05_convnext_b_pl',      pseudo_src='exp01_convnext_small', pseudo_thr=0.9,
                               model_name='convnext_base.fb_in22k_ft_in1k_384', drop_path_rate=0.3),
    'exp06_pl2':          dict(exp_name='exp06_convnext_s_pl2',     pseudo_src='exp03_convnext_s_pl', pseudo_thr=0.9),
    # CLIP (LAION-2B) ön-eğitimli ConvNeXt-Base: dağılım kaymasına dayanıklılık için. Pseudo-label yok (exp03'te LB kazancı yoktu).
    'exp07_clip_b':       dict(exp_name='exp07_convnext_b_clip',
                               model_name='convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384',
                               lr=7e-5, drop_path_rate=0.3),
}

import os, glob, shutil, json, sys
from google.colab import drive
drive.mount('/content/drive')
DRIVE_DIR = '/content/drive/MyDrive/SENG460'
DATA      = '/content/data'
cfg = dict(PRESETS[PRESET])
pseudo_src = cfg.pop('pseudo_src', None)
OUT_DIR = f'{DRIVE_DIR}/{cfg["exp_name"]}'
if pseudo_src:
    cfg['pseudo_csv'] = f'{DRIVE_DIR}/{pseudo_src}/test_probs.csv'
    assert os.path.exists(cfg['pseudo_csv']), f'Pseudo-label kaynağı yok: {cfg["pseudo_csv"]} (önce o deneyi çalıştır)'
os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(DATA, exist_ok=True)
print('PRESET:', PRESET, '| OUT_DIR:', OUT_DIR); print(json.dumps(cfg, indent=1))

!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install -U timm kaggle

# Model adı timm'de var mı? (eğitime başlamadan önce kontrol)
import timm
_mn = cfg.get('model_name', 'convnext_small.fb_in22k_ft_in1k_384')
_avail = timm.list_pretrained(_mn.split('.')[0] + '*')
assert _mn in _avail, f'{_mn} timm {timm.__version__} içinde yok. Mevcut olanlar: {_avail}'
print('model OK:', _mn, '| timm', timm.__version__)
''')

code(r'''
# ---- Veri: Kaggle API (Secrets: KAGGLE_API_TOKEN) veya Drive'daki zip ----
from google.colab import userdata
for k in ['KAGGLE_API_TOKEN', 'KAGGLE_USERNAME', 'KAGGLE_KEY']:
    try:
        v = userdata.get(k)
        if v: os.environ[k] = v
    except Exception:
        pass
has_api = 'KAGGLE_API_TOKEN' in os.environ or ('KAGGLE_USERNAME' in os.environ and 'KAGGLE_KEY' in os.environ)

if not os.path.isdir(f'{DATA}/test/test'):
    if os.path.exists(f'{DRIVE_DIR}/seng-460.zip'):
        shutil.copy(f'{DRIVE_DIR}/seng-460.zip', '/content/seng-460.zip')
    elif has_api:
        !kaggle competitions download -c seng-460 -p /content
    else:
        raise RuntimeError('Veri yok: Secrets\'a KAGGLE_API_TOKEN ekle veya MyDrive/SENG460/seng-460.zip yükle.')
    !unzip -q -o /content/seng-460.zip 'train/train/*' 'test/test/*' 'sample_submission.csv' -d {DATA}

if not glob.glob(f'{DATA}/**/train.csv', recursive=True):
    if os.path.exists(f'{DRIVE_DIR}/train.csv'):
        shutil.copy(f'{DRIVE_DIR}/train.csv', f'{DATA}/train.csv')
    else:
        !kaggle datasets download -d yusufmertyrek/train-csv -p {DATA} --unzip

TRAIN_CSV = glob.glob(f'{DATA}/**/train.csv', recursive=True)[0]
n_tr, n_te = len(os.listdir(f'{DATA}/train/train')), len(os.listdir(f'{DATA}/test/test'))
print('train imgs:', n_tr, '| test imgs:', n_te)
assert n_tr == 6000 and n_te == 1800
''')

code("%%writefile /content/train.py\n" + src)

code(r'''
os.environ.update(TRAIN_CSV=TRAIN_CSV, TRAIN_DIR=f'{DATA}/train/train', TEST_DIR=f'{DATA}/test/test',
                  SAMPLE_SUB=f'{DATA}/sample_submission.csv', OUT_DIR=OUT_DIR, CFG_JSON=json.dumps(cfg))
shutil.rmtree(f'{OUT_DIR}/folds', ignore_errors=True)   # aynı deneyin eski fold dosyalarını temizle
flag = '--debug' if DEBUG else ''
!python -u /content/train.py --folds 0 1 2 3 4 --tag "[{PRESET}]" {flag}
''')

md("## Sonuçlar (eğitimi yarıda durdurduysan da çalışır: biten fold'ları birleştirir)")

code(r'''
import importlib, numpy as np, pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
sys.path.insert(0, '/content')
import train; importlib.reload(train)          # CFG_JSON ortam değişkeninden aynı ayarları okur
scores = train.merge_outputs()
classes = scores['classes']
print(json.dumps({k: v for k, v in scores.items() if k != 'cfg'}, indent=1))

oof = pd.read_csv(f'{OUT_DIR}/oof_probs.csv')
pred = np.array(classes)[oof[classes].values.argmax(1)]
print(classification_report(oof['label'], pred, digits=4))
print(pd.DataFrame(confusion_matrix(oof['label'], pred, labels=classes), index=classes, columns=classes))
sub = pd.read_csv(f'{OUT_DIR}/submission.csv')
assert len(sub) == 1800 and sub['label'].isin(classes).all()
print('test tahmin dağılımı:', sub['label'].value_counts().to_dict())
''')

md("## exp01 ile karşılaştırma + ensemble")

code(r'''
E1 = f'{DRIVE_DIR}/exp01_convnext_small'
o1 = pd.read_csv(f'{E1}/oof_probs.csv'); t1 = pd.read_csv(f'{E1}/test_probs.csv')
o2 = pd.read_csv(f'{OUT_DIR}/oof_probs.csv'); t2 = pd.read_csv(f'{OUT_DIR}/test_probs.csv')
o = o2[['id', 'label']].merge(o1[['id'] + classes], on='id').merge(o2[['id'] + classes], on='id', suffixes=('_1', '_2'))
P1 = o[[c + '_1' for c in classes]].values; P2 = o[[c + '_2' for c in classes]].values
print(f'OOF karşılaştırması {len(o)} görsel ({len(o)//1200} fold)')
for w in [0.0, 0.3, 0.5, 0.7, 1.0]:
    print(f'w_yeni={w:.1f}  OOF macro F1 = {f1_score(o["label"], np.array(classes)[(w*P2 + (1-w)*P1).argmax(1)], average="macro"):.4f}')
t = t2[['id']].merge(t1, on='id').merge(t2, on='id', suffixes=('_1', '_2'))
T1 = t[[c + '_1' for c in classes]].values; T2 = t[[c + '_2' for c in classes]].values
print(f'testte exp01 ile aynı tahmin oranı: {(T1.argmax(1) == T2.argmax(1)).mean():.3f}')
ens = pd.DataFrame({'id': t['id'], 'label': np.array(classes)[(0.5 * T1 + 0.5 * T2).argmax(1)]})
ens.to_csv(f'{OUT_DIR}/submission_ensemble_exp01.csv', index=False)
print('Kaydedildi:', OUT_DIR, sorted(os.listdir(OUT_DIR)))
''')

code(r'''
from google.colab import files
files.download(f'{OUT_DIR}/submission.csv')
''')

if VARIANT == "03":   # orijinal notebook 03: exp07 preset'i ve model kontrolü yok
    _strip = [
        "| `exp07_clip_b` | **CLIP (LAION-2B) ön-eğitimli ConvNeXt-Base**, PL yok – dağılım kaymasına dayanıklılık | ~30–35 dk (tahmin) |\n",
        """    # CLIP (LAION-2B) ön-eğitimli ConvNeXt-Base: dağılım kaymasına dayanıklılık için. Pseudo-label yok (exp03'te LB kazancı yoktu).
    'exp07_clip_b':       dict(exp_name='exp07_convnext_b_clip',
                               model_name='convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384',
                               lr=7e-5, drop_path_rate=0.3),
""",
        """

# Model adı timm'de var mı? (eğitime başlamadan önce kontrol)
import timm
_mn = cfg.get('model_name', 'convnext_small.fb_in22k_ft_in1k_384')
_avail = timm.list_pretrained(_mn.split('.')[0] + '*')
assert _mn in _avail, f'{_mn} timm {timm.__version__} içinde yok. Mevcut olanlar: {_avail}'
print('model OK:', _mn, '| timm', timm.__version__)""",
    ]
    for c in cells:
        for t in _strip:
            c["source"] = c["source"].replace(t, "")
        c["source"] = c["source"].replace(
            "PRESET = 'exp07_clip_b' # 'exp03_pl' | 'exp04_pl_strongaug' | 'exp05_base_pl' | 'exp06_pl2' | 'exp07_clip_b'",
            "PRESET = 'exp03_pl'     # 'exp03_pl' | 'exp04_pl_strongaug' | 'exp05_base_pl' | 'exp06_pl2'")
    assert not any('exp07' in c["source"] or '_avail' in c["source"] for c in cells), 'exp07 izi kaldı'

nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("ok")
