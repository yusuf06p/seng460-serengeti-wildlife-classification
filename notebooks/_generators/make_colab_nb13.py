"""Notebook 13: donuk DINOv2-Giant + LR (Utku'nun fikri, bizim MD kırpmaları) ve son karışım.

Kullanım: python make_colab_nb13.py <out.ipynb>
"""
import json
import sys

out_path = sys.argv[1]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r'''
# SENG460 | Notebook 13: Donuk DINOv2-Giant + son karışım

- **Eğitim yok.** DINOv2-Giant yalnızca özellik çıkarır, üstüne lojistik regresyon (LR) kurulur.
- **Fold'lar exp13 ile aynı** (kamera-kümeli), kırpmalar bizim `crops_v2.csv`.
- **exp12 ailesi kullanılmaz.** Karışım: exp10 + exp13 + DINOv2-G + ens4.
- Ağırlıklar ve eşikler sonuç görülmeden sabitlendi. Son hücre **YÜKLE / YÜKLEME** der.
- Özellikler Drive'a kaydedilir; kopma olursa `Run all` kaldığı yerden sürer.
''')

code(r'''
import os, sys, glob, shutil, json, time
from google.colab import drive
drive.mount('/content/drive')

DRIVE_DIR = '/content/drive/MyDrive/SENG460'
DATA      = '/content/data'
OUT_DIR   = f'{DRIVE_DIR}/exp15_dinov2g_probe'
MODEL     = 'vit_giant_patch14_reg4_dinov2.lvd142m'
IMG_H, IMG_W, TRIM = 294, 392, 14
LR_C      = 0.002                 # Utku'nun DINOv2-G için kullandığı değer, aranmıyor
PRETRAINED = True
for d in [OUT_DIR, DATA]:
    os.makedirs(d, exist_ok=True)

!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install -U timm kaggle

# Gerekli dosyalar en başta kontrol edilir: eksik varsa 10 dk sonra değil şimdi dursun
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
    'exp13': find_exp(['exp13_eva02_camgkf_soup', 'exp13']),
    'exp12': find_exp(['exp12_vit_l_datacompxl_inat21_md', 'exp12'], ('oof_probs_full.csv', 'test_probs_full.csv')),
}
CROP_CSV = f'{DRIVE_DIR}/megadetector/crops_v2.csv'
print(json.dumps(EXP, indent=2))
missing = [k for k, v in EXP.items() if v is None]
assert not missing, f'Drive\'da eksik: {missing}'
assert os.path.exists(CROP_CSV), CROP_CSV
print('Bütün girdiler hazır.')
''')

code(r'''
# ---- Yarışma verisi (notebook 12 ile aynı) ----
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
        shutil.copy(f'{DRIVE_DIR}/seng-460.zip', '/content/seng-460.zip')
    elif has_api:
        !kaggle competitions download -c seng-460 -p /content
    else:
        raise RuntimeError('Veri yok: Secrets\'a KAGGLE_API_TOKEN ekle veya MyDrive/SENG460/seng-460.zip yükle.')
    !unzip -q -o /content/seng-460.zip 'train/train/*' 'test/test/*' 'sample_submission.csv' -d {DATA}

n_tr, n_te = len(os.listdir(f'{DATA}/train/train')), len(os.listdir(f'{DATA}/test/test'))
print('train:', n_tr, '| test:', n_te)
assert n_tr == 6000 and n_te == 1800 and os.path.exists(f'{DATA}/sample_submission.csv')
''')

code(r'''
# ---- Etiketler, exp13 fold'ları ve görüntü görüşleri ----
import numpy as np, pandas as pd
from PIL import Image

C   = ['empty', 'gazellegrants', 'gazellethomsons', 'hartebeest', 'impala', 'wildebeest']
ref = pd.read_csv(f"{EXP['exp13']}/oof_probs.csv")          # id, label, fold
tr_ids, y, fold = ref['id'].values, ref['label'].map({c: i for i, c in enumerate(C)}).values, ref['fold'].values
te_ids = pd.read_csv(f'{DATA}/sample_submission.csv')['id'].values
assert len(tr_ids) == 6000 and len(te_ids) == 1800 and set(fold) == {0, 1, 2, 3, 4}

cb = pd.read_csv(CROP_CSV).set_index('id')
assert cb.index.is_unique and set(tr_ids) <= set(cb.index) and set(te_ids) <= set(cb.index)

def load_view(split, i, view):
    """view: 'full' (şerit kesik tam kare) | 'crop' (crops_v2 kutusu) | 'wide' (kutunun 1.25 katı)"""
    im = Image.open(f'{DATA}/{split}/{split}/{i}.jpg').convert('RGB')
    W, H = im.size
    if view == 'full':
        im = im.crop((0, 0, W, H - TRIM))
    else:
        r = cb.loc[i]
        x0, y0, x1, y1 = r.x0 * W, r.y0 * H, r.x1 * W, r.y1 * H
        if view == 'wide':
            s = min(1.25, W / (x1 - x0), H / (y1 - y0))
            w, h, cx, cy = (x1 - x0) * s, (y1 - y0) * s, (x0 + x1) / 2, (y0 + y1) / 2
            x0 = min(max(cx - w / 2, 0), W - w); y0 = min(max(cy - h / 2, 0), H - h)
            x1, y1 = x0 + w, y0 + h
        if min(y1, H - TRIM) - y0 >= 48:
            y1 = min(y1, H - TRIM)
        im = im.crop((x0, y0, x1, y1))
    return np.asarray(im.resize((IMG_W, IMG_H), Image.BICUBIC), dtype=np.uint8)

hc = {'train': cb.loc[tr_ids, 'has_crop'].values.astype(bool), 'test': cb.loc[te_ids, 'has_crop'].values.astype(bool)}
IDS = {'train': tr_ids, 'test': te_ids}
print({k: round(v.mean(), 3) for k, v in hc.items()}, '(beklenen ~0.566 / ~0.561)')
''')

code(r'''
# ---- DINOv2-Giant özellikleri (A100'de tahminen 5-10 dk, L4'te 20-30 dk) ----
import torch, timm
from concurrent.futures import ThreadPoolExecutor
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
JOBS = [(s, v) for s in ('train', 'test') for v in ('full', 'crop', 'wide')]
fpath = lambda s, v: f'{OUT_DIR}/feat_{s}_{v}.npy'
n_exp = lambda s, v: len(IDS[s]) if v == 'full' else int(hc[s].sum())
todo  = [(s, v) for s, v in JOBS if not (os.path.exists(fpath(s, v)) and len(np.load(fpath(s, v), mmap_mode='r')) == n_exp(s, v))]
print('Çıkarılacak:', todo)

if todo:
    model = timm.create_model(MODEL, pretrained=PRETRAINED, num_classes=0, dynamic_img_size=True).to(DEV).eval()
    dc = timm.data.resolve_model_data_config(model)
    mean = torch.tensor(dc['mean'], device=DEV).view(1, 3, 1, 1) * 255
    std  = torch.tensor(dc['std'],  device=DEV).view(1, 3, 1, 1) * 255
    dt   = torch.bfloat16 if DEV == 'cpu' or torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16

    @torch.no_grad()
    def embed(x):
        with torch.autocast(DEV, dtype=dt):
            f = model.forward_features(x)
        f = f.float()
        return torch.cat([f[:, 0], f[:, model.num_prefix_tokens:].mean(1)], 1)

    BS = 32
    with ThreadPoolExecutor(8) as ex:
        for s, v in todo:
            ids = IDS[s] if v == 'full' else IDS[s][hc[s]]
            t0, out = time.time(), []
            for k in range(0, len(ids), BS):
                a = np.stack(list(ex.map(lambda i: load_view(s, i, v), ids[k:k + BS])))
                x = (torch.from_numpy(a).to(DEV).permute(0, 3, 1, 2).float() - mean) / std
                out.append(((embed(x) + embed(x.flip(3))) / 2).cpu().numpy())
                if k // BS == 10:
                    print(f'  {s}/{v}: {(k + BS) / (time.time() - t0):.0f} görsel/s, tahmini {len(ids) * (time.time() - t0) / (k + BS) / 60:.1f} dk')
            F_ = np.concatenate(out).astype(np.float32)
            assert len(F_) == n_exp(s, v) and np.isfinite(F_).all()
            np.save(fpath(s, v) + '.tmp.npy', F_); os.replace(fpath(s, v) + '.tmp.npy', fpath(s, v))
            print(f'{s}/{v}: {F_.shape} {time.time() - t0:.0f}s kaydedildi')
    del model
    if DEV == 'cuda':
        torch.cuda.empty_cache()
print('Özellikler hazır.')
''')

code(r'''
# ---- Kamera-kümeli 5 fold lojistik regresyon (CPU, birkaç dk) ----
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, log_loss

l2 = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
X = {}
for s in ('train', 'test'):
    full = np.load(fpath(s, 'full'))
    crop = full.copy()                                    # kırpması olmayan görselde tam kare kullanılır
    crop[hc[s]] = (np.load(fpath(s, 'crop')) + np.load(fpath(s, 'wide'))) / 2
    X[s] = {'full': l2(full), 'crop': l2(crop)}

f1 = lambda P: f1_score(y, P.argmax(1), average='macro')
OOFP, TESTP = {}, {}
for v in ('crop', 'full'):
    o, t = np.zeros((len(y), 6)), np.zeros((len(te_ids), 6))
    for k in range(5):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=LR_C, max_iter=2000)).fit(X['train'][v][fold != k], y[fold != k])
        assert list(m.classes_) == list(range(6))
        o[fold == k] = m.predict_proba(X['train'][v][fold == k])
        t += m.predict_proba(X['test'][v]) / 5
    OOFP[v], TESTP[v] = o, t
    print(f'DINOv2-G {v}: OOF {f1(o):.4f} | LL {log_loss(y, o):.4f}')
W_CROP = 0.72                                             # exp13 ile aynı çift görüş ağırlığı
O_dino = W_CROP * OOFP['crop'] + (1 - W_CROP) * OOFP['full']
T_dino = W_CROP * TESTP['crop'] + (1 - W_CROP) * TESTP['full']
print(f'DINOv2-G çift görüş: OOF {f1(O_dino):.4f} | LL {log_loss(y, O_dino):.4f}')
pd.DataFrame(O_dino, columns=C).assign(id=tr_ids, label=ref['label'].values, fold=fold).to_csv(f'{OUT_DIR}/oof_probs.csv', index=False)
pd.DataFrame(T_dino, columns=C).assign(id=te_ids).to_csv(f'{OUT_DIR}/test_probs.csv', index=False)
''')

md(r'''
## Son karışım ve karar
Önce elimizdeki 0.883'lük dosya yeniden üretilir; tutmazsa hücre durur. Sonra sabit ağırlıklı yeni karışım değerlendirilir.
''')

code(r'''
def load(e, sfx=''):
    o = pd.read_csv(f'{EXP[e]}/oof_probs{sfx}.csv').set_index('id').loc[tr_ids, C].values
    t = pd.read_csv(f'{EXP[e]}/test_probs{sfx}.csv').set_index('id').loc[te_ids, C].values
    assert np.isfinite(o).all() and np.isfinite(t).all()
    return o, t

def geo(ps, ws):
    z = sum(w * np.log(np.clip(p, 1e-6, 1)) for p, w in zip(ps, ws))
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)

P = {e: load(e) for e in ('exp01', 'exp03', 'exp07', 'exp08', 'exp10', 'exp13')}
P['ens4']  = tuple(sum(P[e][i] for e in ('exp01', 'exp03', 'exp07', 'exp08')) / 4 for i in (0, 1))
P['e12f']  = load('exp12', '_full')                        # yalnızca HYBRID'i yeniden üretmek için
P['dino']  = (O_dino, T_dino)
mix = lambda spec: tuple(geo([P[k][i] for k in spec], list(spec.values())) for i in (0, 1))

# 0.55/0.45 EVA, %12 exp12_full, %18 ens4  ->  LB 0.883 dosyası
HYB  = mix({'exp10': .55 * .70, 'exp13': .45 * .70, 'e12f': .12, 'ens4': .18})
CONS = mix({'exp10': .375, 'exp13': .375, 'ens4': .25})
NEW  = mix({'exp10': .36, 'exp13': .36, 'dino': .12, 'ens4': .16})
assert abs(f1(HYB[0]) - 0.9202) < 1e-4, f'HYBRID OOF tutmadı: {f1(HYB[0]):.4f}'
hyb_csv = f"{EXP['exp13']}/SUB_14DEC_NB12_4_HYBRID_eva10x_12full12_ens4.csv"
if os.path.exists(hyb_csv):
    lab = pd.read_csv(hyb_csv).set_index('id').loc[te_ids, 'label'].values
    n_bad = int((np.array(C)[HYB[1].argmax(1)] != lab).sum())
    assert n_bad == 0, f'HYBRID test etiketleri {n_bad} satırda tutmadı'
    print('0.883 dosyası birebir yeniden üretildi.')

def row(n, M):
    ff = [f1_score(y[fold == k], M[0][fold == k].argmax(1), average='macro') - f1_score(y[fold == k], CONS[0][fold == k].argmax(1), average='macro') for k in range(5)]
    print(f'{n:32s} OOF {f1(M[0]):.4f} | LL {log_loss(y, M[0]):.4f} | CONS\'a karşı fold {sum(d > 0 for d in ff)}/5 | '
          f'test farkı: HYBRID {int((M[1].argmax(1) != HYB[1].argmax(1)).sum())}, CONS {int((M[1].argmax(1) != CONS[1].argmax(1)).sum())}')

row('CONS   (LB 0.882, exp12 yok)', CONS)
row('HYBRID (LB 0.883)', HYB)
row('YENİ   (EVA + DINOv2-G + ens4)', NEW)
err = lambda Q: (Q.argmax(1) != y).astype(float)
print('DINOv2-G hata korelasyonu:', {k: round(float(np.corrcoef(err(O_dino), err(P[k][0]))[0, 1]), 2) for k in ('exp10', 'exp13', 'ens4')})

sub = pd.DataFrame({'id': te_ids, 'label': np.array(C)[NEW[1].argmax(1)]})
assert len(sub) == 1800 and sub['id'].is_unique and sub['label'].isin(C).all()
name = 'SUB_14DEC_NB13_FINAL_eva10x_dinov2g12_ens4.csv'
sub.to_csv(f'{OUT_DIR}/{name}', index=False); sub.to_csv(f'/content/{name}', index=False)
print('\nTahmin dağılımı:', sub['label'].value_counts().to_dict())

checks = {
    'DINOv2-G tek başına OOF >= 0.890': f1(O_dino) >= 0.890,
    'Karışım OOF >= 0.919': f1(NEW[0]) >= 0.919,
    'Karışım LogLoss < 0.2932 (HYBRID)': log_loss(y, NEW[0]) < 0.2932,
}
for k, v in checks.items():
    print(('✅ ' if v else '❌ ') + k)
print('\n>>> KARAR:', 'YÜKLE -> ' + name if all(checks.values()) else 'YÜKLEME. HYBRID + CONS seçili kalsın.')
''')

code(r'''
from google.colab import files
for p in [f'/content/{name}', f'{OUT_DIR}/oof_probs.csv', f'{OUT_DIR}/test_probs.csv']:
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
print("Notebook 13 üretildi:", out_path)
