"""Notebook 08 (Colab): MegaDetector ile hayvanı bul -> kırp/yakınlaştır -> ConvNeXt-S eğit -> exp01 ile birleştir.
Kullanım: python make_colab_nb08.py <base_train_py> <out.ipynb>
<base_train_py> = _generators/train_colab_base.py (exp01 train.py kaynağı).
"""
import json, sys

base_path, out_path = sys.argv[1], sys.argv[2]
DEFAULT_PRESET = sys.argv[3] if len(sys.argv) > 3 else 'exp08_md_crop'   # 09 notebook'u: exp09_md_crop_base
src = open(base_path, encoding='utf-8').read()

def patch(old, new, count=1):
    global src
    assert src.count(old) == count, (old[:60], src.count(old))
    src = src.replace(old, new)

# --- CFG: yeni alanlar + ortam değişkeninden override ---
patch("""    save_weights    = False,   # True: fold ağırlıklarını .pth kaydeder (~200MB/fold)
)
""", """    save_weights    = False,   # True: fold ağırlıklarını .pth kaydeder (~200MB/fold)
    crop_scale_min  = 0.5,     # RandomResizedCrop alan alt sınırı
    color_strength  = 1.0,     # parlaklık/kontrast/doygunluk aralığı çarpanı
    gray_p          = 0.0,     # rastgele gri tonlama olasılığı
    crop_csv        = '',      # MegaDetector kırpma kutuları (id,has_crop,x0,y0,x1,y1 normalize); boş = tam görsel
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

# --- görsel yükleme: varsa MegaDetector kutusuna göre kırp + 288x384'e büyüt ---
patch("""def load_images(paths):
    H, W = CFG['img_h'], CFG['img_w']
    def load(p):
        im = Image.open(p).convert('RGB')
        if im.size != (W, H):
            im = im.resize((W, H), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)
    with ThreadPoolExecutor(8) as ex:
        return np.stack(list(ex.map(load, paths)))
""", """def load_crop_boxes(ids):
    # id -> (x0,y0,x1,y1) normalize kutu; kutu yoksa None (tam görsel)
    if not CFG['crop_csv']:
        return [None] * len(ids)
    cb = pd.read_csv(CFG['crop_csv']).set_index('id')
    missing = [i for i in ids if i not in cb.index]
    assert not missing, f'crop_csv içinde olmayan id: {len(missing)} (ör. {missing[:3]})'
    cb = cb.loc[list(ids)]
    return [tuple(r) if h else None for h, r in zip(cb['has_crop'].values, cb[['x0', 'y0', 'x1', 'y1']].values)]


def load_images(paths, boxes=None):
    H, W = CFG['img_h'], CFG['img_w']
    boxes = list(boxes) if boxes is not None else [None] * len(paths)
    def load(a):
        p, bx = a
        im = Image.open(p).convert('RGB')
        if bx is not None:
            w, h = im.size
            im = im.crop((bx[0] * w, bx[1] * h, bx[2] * w, bx[3] * h)).resize((W, H), Image.BICUBIC)
        elif im.size != (W, H):
            im = im.resize((W, H), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)
    with ThreadPoolExecutor(8) as ex:
        return np.stack(list(ex.map(load, zip(list(paths), boxes))))
""")
patch("""    train_imgs = load_images(train_df['path'])
    test_imgs = load_images(test_df['path'])
    print(f'{tag} görseller yüklendi {train_imgs.shape} {test_imgs.shape} {time.time()-t0:.0f}s', flush=True)
""", """    tr_boxes, te_boxes = load_crop_boxes(train_df['id']), load_crop_boxes(test_df['id'])
    train_imgs = load_images(train_df['path'], tr_boxes)
    test_imgs = load_images(test_df['path'], te_boxes)
    print(f'{tag} görseller yüklendi {train_imgs.shape} {test_imgs.shape} {time.time()-t0:.0f}s | '
          f'kırpılan: train {sum(b is not None for b in tr_boxes)}, test {sum(b is not None for b in te_boxes)}', flush=True)
    print(f'{tag} CFG: ' + json.dumps({k: CFG[k] for k in ['exp_name', 'model_name', 'img_h', 'img_w', 'epochs', 'lr',
          'crop_scale_min', 'color_strength', 'gray_p', 'crop_csv']}), flush=True)
""")

# ---------------- notebook ----------------
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# SENG460 | Notebook 08 (Colab): MegaDetector kırpma + ConvNeXt-S → exp01 ile birleştirme

**Neden (12-10 analizi):**
- exp01/02/03/07 hep **tam görsel** modeli; testte birbirleriyle %94–98 aynı tahmin ediyorlar → aynı hataları yapıyorlar, ensemble/PL işe yaramadı.
- Hata ve belirsiz test görsellerinin ~1/3'ünde hayvan **çok küçük/uzak** (288×384'te birkaç piksel). Ayrıca aynı kamera sahnesi
  farklı türlerle tekrar ediyor (yakın-kopya sahnelerde etiket aynılığı sadece %44–56) → **arka plan bilgi taşımıyor, hayvana bakmak lazım.**
- Çözüm: MegaDetector (türden bağımsız "hayvan var/nerede" dedektörü) ile hayvanı bul, o bölgeyi **yakınlaştırıp** ayrı bir model eğit.
  Bu model exp01'den gerçekten **farklı bir görüş** → hatalar daha az korele → ensemble'ın LB'de işe yarama şansı var.

**Akış:** (1) veri (2) MegaDetector train+test (ilk seferde ~10 dk, sonra Drive'dan okunur) (3) kırpma kutuları + istatistik
(4) ConvNeXt-S'i kırpılmış görsellerle eğit (5 fold) (5) exp01 ile OOF'ta ağırlık/kapı analizi + submission dosyaları.

Çıktılar Drive'a: `MyDrive/SENG460/exp08_md_crop/` ve `MyDrive/SENG460/megadetector/`.
""")

code(r'''
PRESET = '__DEFAULT_PRESET__'   # 'exp08_md_crop' | 'exp09_md_crop_base'
DEBUG  = False          # True: 2 epoch hızlı test

PRESETS = {
    # kırpılmış görsel zaten hayvana odaklı -> rastgele kırpma daha yumuşak (alan 0.6-1)
    'exp08_md_crop': dict(exp_name='exp08_md_crop', crop_scale_min=0.6),
    # aynı kırpmalar, daha büyük model (ImageNet-22k ConvNeXt-Base) -> exp01 + exp08 + exp09 üçlü ensemble için
    'exp09_md_crop_base': dict(exp_name='exp09_md_crop_base', crop_scale_min=0.6,
                               model_name='convnext_base.fb_in22k_ft_in1k_384', drop_path_rate=0.3),
}

import os, glob, shutil, json, sys
from google.colab import drive
drive.mount('/content/drive')
DRIVE_DIR = '/content/drive/MyDrive/SENG460'
DATA      = '/content/data'
MD_DIR    = f'{DRIVE_DIR}/megadetector'
cfg = dict(PRESETS[PRESET])
OUT_DIR = f'{DRIVE_DIR}/{cfg["exp_name"]}'
E1 = f'{DRIVE_DIR}/exp01_convnext_small'
assert os.path.exists(f'{E1}/oof_probs.csv') and os.path.exists(f'{E1}/test_probs.csv'), f'exp01 çıktıları yok: {E1}'
for d in [OUT_DIR, DATA, MD_DIR]: os.makedirs(d, exist_ok=True)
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

md("""
## MegaDetector (MDv5a) – train + test
Ayrı bir sanal ortamda (`/content/mdenv`) kurulur → Colab'ın torch/timm kurulumuna dokunmaz.
Sonuç `MyDrive/SENG460/megadetector/md_v5a.json` olarak saklanır; dosya varsa bu hücre hiçbir şey çalıştırmaz.
""")

code(r'''
MD_JSON = f'{MD_DIR}/md_v5a.json'
if not os.path.exists(MD_JSON):
    import time; _t = time.time()
    !pip -q install virtualenv
    !virtualenv -q --system-site-packages /content/mdenv
    !/content/mdenv/bin/pip -q install megadetector
    !/content/mdenv/bin/python -c "import torch; print('md ortamı: torch', torch.__version__, '| cuda', torch.cuda.is_available())"
    # DATA altında sadece train/train ve test/test görselleri var (csv'ler görsel değil, atlanır)
    !/content/mdenv/bin/python -m megadetector.detection.run_detector_batch MDV5A {DATA} /content/md_v5a.json --recursive --output_relative_filenames --threshold 0.05
    shutil.copy('/content/md_v5a.json', MD_JSON)
    print(f'MegaDetector bitti: {(time.time()-_t)/60:.1f} dk')
else:
    print('MegaDetector sonucu Drive\'da var, tekrar çalıştırılmıyor:', MD_JSON)
''')

md("## Kırpma kutuları + istatistik")

code(r'''
import numpy as np, pandas as pd
md_res = json.load(open(MD_JSON))
animal_ids = [k for k, v in md_res['detection_categories'].items() if v == 'animal']
W, H = 384, 288

def crop_box(dets, thr=0.2, thr_lo=0.1, min_w_frac=0.3, max_area=0.7):
    # güveni >= thr olan hayvan kutularının birleşimi (yoksa en iyi kutu >= thr_lo); %15 + 8px pay; 4:3 oran;
    # en fazla ~3.3x yakınlaştırma (genişlik >= 0.3W); kutu görselin %70'inden büyükse kırpma yok (tam görsel)
    conf = max([d['conf'] for d in dets], default=0.0)
    keep = [d for d in dets if d['conf'] >= thr]
    if not keep and conf >= thr_lo:
        keep = [max(dets, key=lambda d: d['conf'])]
    full = dict(has_crop=0, x0=0.0, y0=0.0, x1=1.0, y1=1.0, md_conf=conf, n_det=len(keep), zoom=1.0)
    if not keep:
        return full
    bx = np.array([[d['bbox'][0] * W, d['bbox'][1] * H, (d['bbox'][0] + d['bbox'][2]) * W, (d['bbox'][1] + d['bbox'][3]) * H] for d in keep])
    x0, y0, x1, y1 = bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max()
    m = 0.15 * max(x1 - x0, y1 - y0) + 8
    x0, y0, x1, y1 = x0 - m, y0 - m, x1 + m, y1 + m
    w = min(max(x1 - x0, (y1 - y0) * W / H, min_w_frac * W), W); h = w * H / W
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0 = min(max(cx - w / 2, 0), W - w); y0 = min(max(cy - h / 2, 0), H - h)
    if w * h > max_area * W * H:
        return full
    return dict(has_crop=1, x0=x0 / W, y0=y0 / H, x1=(x0 + w) / W, y1=(y0 + h) / H, md_conf=conf, n_det=len(keep), zoom=W / w)

rows = []
for im in md_res['images']:
    f = im['file'].replace('\\', '/')
    dets = [d for d in (im.get('detections') or []) if d['category'] in animal_ids]
    rows.append(dict(id=os.path.splitext(os.path.basename(f))[0], split=f.split('/')[0], failure=im.get('failure'), **crop_box(dets)))
crops = pd.DataFrame(rows)
print('MD hata veren görsel:', crops['failure'].notna().sum())
assert (crops['split'] == 'train').sum() == 6000 and (crops['split'] == 'test').sum() == 1800, crops['split'].value_counts()
CROP_CSV = f'{MD_DIR}/crops.csv'
crops.drop(columns=['failure']).to_csv(CROP_CSV, index=False)
cfg['crop_csv'] = CROP_CSV

tr = pd.read_csv(TRAIN_CSV).merge(crops, on='id')
stat = tr.groupby('label').agg(n=('id', 'size'), md_conf_ge_02=('md_conf', lambda s: (s >= 0.2).mean()),
                               kirpildi=('has_crop', 'mean'), zoom_medyan=('zoom', lambda s: s[s > 1].median()))
print(stat.round(3))
te = crops[crops.split == 'test']
print(f"\ntest: md_conf>=0.2 {(te.md_conf >= 0.2).mean():.3f} | kırpıldı {te.has_crop.mean():.3f} | zoom medyan {te.zoom[te.zoom > 1].median():.2f}")
print(f"train: md_conf>=0.2 {(tr.md_conf >= 0.2).mean():.3f} | kırpıldı {tr.has_crop.mean():.3f} | zoom medyan {tr.zoom[tr.zoom > 1].median():.2f}")
''')

code(r'''
# Görsel kontrol: rastgele 8 train görseli (üst: orijinal + kutu, alt: modele giden kırpılmış görsel)
import matplotlib.pyplot as plt, matplotlib.patches as mpa
from PIL import Image
smp = tr[tr.has_crop == 1].sample(8, random_state=0)
fig, ax = plt.subplots(2, 8, figsize=(24, 5.5))
for k, r in enumerate(smp.itertuples()):
    im = Image.open(f'{DATA}/train/train/{r.id}.jpg').convert('RGB')
    ax[0, k].imshow(im); ax[0, k].add_patch(mpa.Rectangle((r.x0 * W, r.y0 * H), (r.x1 - r.x0) * W, (r.y1 - r.y0) * H, fill=False, color='red', lw=2))
    ax[0, k].set_title(f'{r.label[:10]} conf {r.md_conf:.2f}', fontsize=9)
    ax[1, k].imshow(im.crop((r.x0 * W, r.y0 * H, r.x1 * W, r.y1 * H)).resize((W, H), Image.BICUBIC)); ax[1, k].set_title(f'zoom {r.zoom:.1f}x', fontsize=9)
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.show()
''')

code("%%writefile /content/train.py\n" + src)

md("## Eğitim (5 fold, her fold sonunda Drive'a kayıt)")

code(r'''
os.environ.update(TRAIN_CSV=TRAIN_CSV, TRAIN_DIR=f'{DATA}/train/train', TEST_DIR=f'{DATA}/test/test',
                  SAMPLE_SUB=f'{DATA}/sample_submission.csv', OUT_DIR=OUT_DIR, CFG_JSON=json.dumps(cfg))
shutil.rmtree(f'{OUT_DIR}/folds', ignore_errors=True)   # aynı deneyin eski fold dosyalarını temizle
flag = '--debug' if DEBUG else ''
!python -u /content/train.py --folds 0 1 2 3 4 --tag "[{PRESET}]" {flag}
''')

md("## Sonuçlar (eğitimi yarıda durdurduysan da çalışır: biten fold'ları birleştirir)")

code(r'''
import importlib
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
''')

md("""
## exp01 ile birleştirme (karar burada)
- `w`: kırpma modelinin ağırlığı. `kapı`: sadece MegaDetector'ın kırptığı (yakınlaştırdığı) görsellerde birleştir, diğerlerinde exp01.
- Yazılan dosyalar: `submission.csv` (exp08 tek), `submission_ens050.csv` (eşit ağırlık), `submission_ens_best.csv` (OOF'ta en iyi kural).
""")

code(r'''
o1 = pd.read_csv(f'{E1}/oof_probs.csv'); t1 = pd.read_csv(f'{E1}/test_probs.csv')
o8 = pd.read_csv(f'{OUT_DIR}/oof_probs.csv'); t8 = pd.read_csv(f'{OUT_DIR}/test_probs.csv')
o = o8[['id', 'label']].merge(o1[['id'] + classes], on='id').merge(o8[['id'] + classes], on='id', suffixes=('_1', '_8')).merge(crops[['id', 'has_crop', 'zoom']], on='id')
t = t8[['id']].merge(t1, on='id').merge(t8, on='id', suffixes=('_1', '_8')).merge(crops[['id', 'has_crop', 'zoom']], on='id')
P1, P8 = o[[c + '_1' for c in classes]].values, o[[c + '_8' for c in classes]].values
T1, T8 = t[[c + '_1' for c in classes]].values, t[[c + '_8' for c in classes]].values
Y = o['label'].values; C = np.array(classes)
f1 = lambda P: f1_score(Y, C[P.argmax(1)], average='macro')
print(f'OOF {len(o)} görsel | exp01 {f1(P1):.4f} | exp08 {f1(P8):.4f}')
print(f'OOF aynı tahmin: {(P1.argmax(1) == P8.argmax(1)).mean():.3f} | test aynı tahmin: {(T1.argmax(1) == T8.argmax(1)).mean():.3f}')
unc = T1.max(1) < 0.9
print(f'test: exp01 belirsiz ({unc.sum()}) görsellerde aynı tahmin {(T1.argmax(1) == T8.argmax(1))[unc].mean():.3f}, emin olanlarda {(T1.argmax(1) == T8.argmax(1))[~unc].mean():.3f}')

# yakınlaştırma seviyesine göre doğruluk: kırpma nerede yardım ediyor?
zb = pd.cut(o['zoom'], [0, 1.001, 1.5, 2.2, 10], labels=['kırpma yok', '1-1.5x', '1.5-2.2x', '>2.2x'])
print(pd.DataFrame({'n': zb.value_counts().sort_index(),
                    'acc_exp01': pd.Series(P1.argmax(1) == pd.Series(Y).map({c: i for i, c in enumerate(classes)}).values).groupby(zb.values, observed=False).mean(),
                    'acc_exp08': pd.Series(P8.argmax(1) == pd.Series(Y).map({c: i for i, c in enumerate(classes)}).values).groupby(zb.values, observed=False).mean()}).round(3))

res = {}
for w in np.round(np.arange(0, 1.01, 0.1), 1):
    res[f'w={w}'] = f1((1 - w) * P1 + w * P8)
g = o['has_crop'].values[:, None] == 1
for w in [0.3, 0.5, 0.7]:
    res[f'kapı w={w}'] = f1(np.where(g, (1 - w) * P1 + w * P8, P1))
for k, v in res.items(): print(f'{k:12s} OOF macro F1 {v:.4f}')
best = max(res, key=res.get); print('OOF en iyi kural:', best, f'{res[best]:.4f}')

def rule(A1, A8, hc, name):
    w = float(name.split('=')[1])
    E = (1 - w) * A1 + w * A8
    return np.where(hc[:, None] == 1, E, A1) if name.startswith('kapı') else E
tg = t['has_crop'].values
for name, fn in [('w=0.5', 'submission_ens050.csv'), (best, 'submission_ens_best.csv')]:
    Tp = rule(T1, T8, tg, name)
    pd.DataFrame({'id': t['id'], 'label': C[Tp.argmax(1)]}).to_csv(f'{OUT_DIR}/{fn}', index=False)
    print(f'{fn}: kural {name} | testte exp01 ile aynı {(Tp.argmax(1) == T1.argmax(1)).mean():.3f} | dağılım {pd.Series(C[Tp.argmax(1)]).value_counts().to_dict()}')

# exp09 gibi ikinci kırpma modeli ise: exp01 + exp08 + bu model (eşit ağırlık)
E8 = f'{DRIVE_DIR}/exp08_md_crop'
if cfg['exp_name'] != 'exp08_md_crop' and os.path.exists(f'{E8}/oof_probs.csv'):
    o8b = o[['id']].merge(pd.read_csv(f'{E8}/oof_probs.csv'), on='id')[classes].values
    t8b = t[['id']].merge(pd.read_csv(f'{E8}/test_probs.csv'), on='id')[classes].values
    # LB dersi (12-11): kırpma modeli tek başına zayıf (0.829), exp01 ile 50/50 iyi (0.847) -> tam görsel / kırpma 50/50 tut
    P18 = (P1 + o8b) / 2
    PB = 0.5 * P1 + 0.25 * o8b + 0.25 * P8          # dengeli: tam görsel %50, iki kırpma modeli %25'er
    print(f'\nexp08 OOF {f1(o8b):.4f} | exp01+exp08 (LB 0.847) {f1(P18):.4f} | DENGELİ 0.5/0.25/0.25 {f1(PB):.4f} | '
          f'eşit üçlü {f1(P1 + o8b + P8):.4f} | exp08+bu {f1(o8b + P8):.4f}')
    fo = o[['id']].merge(pd.read_csv(f'{E1}/oof_probs.csv')[['id', 'fold']], on='id')['fold'].values
    for k in sorted(set(fo)):
        m = fo == k; g = lambda P: f1_score(Y[m], C[P[m].argmax(1)], average='macro')
        print(f'  fold {k}: exp01+exp08 {g(P18):.4f} | dengeli {g(PB):.4f} | {"DAHA İYİ" if g(PB) > g(P18) else "-"}')
    T3 = 0.5 * T1 + 0.25 * t8b + 0.25 * T8
    fn = f'submission_ens_01_08_{cfg["exp_name"][:5]}_dengeli.csv'
    pd.DataFrame({'id': t['id'], 'label': C[T3.argmax(1)]}).to_csv(f'{OUT_DIR}/{fn}', index=False)
    print(f'{fn} | testte exp01 ile aynı {(T3.argmax(1) == T1.argmax(1)).mean():.3f} | '
          f'exp01+exp08 (LB 0.847) ile farklı tahmin: {(T3.argmax(1) != (T1 + t8b).argmax(1)).sum()} görsel')
print('Kaydedildi:', sorted(os.listdir(OUT_DIR)))
''')

code(r'''
from google.colab import files
_f = glob.glob(f'{OUT_DIR}/submission_ens_01_08_*.csv')   # exp09: üçlü ensemble; exp08: ens_best
files.download(_f[0] if _f else f'{OUT_DIR}/submission_ens_best.csv')
''')

nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    c["source"] = c["source"].replace('__DEFAULT_PRESET__', DEFAULT_PRESET).splitlines(keepends=True)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("ok")
