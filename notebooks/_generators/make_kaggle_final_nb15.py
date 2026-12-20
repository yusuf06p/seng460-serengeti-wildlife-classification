"""Kaggle Final Submission & Evaluation Notebook Generator (SENG460).

Üretilen notebook Kaggle'da (CPU, internetsiz dahi) ~15 saniyede 'Save & Run All' ile
çalışır ve resmi seçili final submission olan SAFE_GIANT (Public 0.886 / Private 0.931)
dosyasını /kaggle/working/submission.csv olarak 1800/1800 birebir üretir.

Kullanım:
  python3 notebooks/_generators/make_kaggle_final_nb15.py notebooks/15_kaggle_final_0931_submission.ipynb
"""
import json
import sys

out_path = sys.argv[1] if len(sys.argv) > 1 else "notebooks/15_kaggle_final_0931_submission.ipynb"
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r'''
# SENG460 – Serengeti Wildlife Classification | Final Solution Notebook

**Resmi Seçili Final Skoru:** **Private LB `0.931` | Public LB `0.886`** (`SAFE_GIANT`)  
*(En yüksek tekil Private LB çıktılarımız: `HYBRID` & `MEGA_HYBRID` = **Private LB `0.932`**)*

---

## 1. Çözüm Özeti ve Gelişim Kronolojisi
Bu yarışmada 6 sınıflı Snapshot Serengeti kapan kamerası görselleri (`384×288`, 6000 train / 1800 test, metrik: **Macro F1**) için çoklu-mimari ve çoklu-ön-eğitimli bir ensemble sistemi kuruldu.  
Modeller, 30+ foldluk derin öğrenme eğitimi Kaggle'ın 12 saatlik tek oturum sınırını aştığı için **Colab Pro A100-80GB** üzerinde eğitildi; bu Kaggle notebook'u ise üretilen 5-fold kamera-kümeli OOF/Test olasılıklarını birleştirerek **tüm değerlendirme metriklerini canlı hesaplar** ve resmi final submission dosyasını (`/kaggle/working/submission.csv`) **1800/1800 birebir** yeniden üretir.

| Aşama / Deney | Mimari & Yöntem | Çözünürlük | 5-Fold OOF F1 | Public LB | Private LB |
|---|---|---|---:|---:|---:|
| `exp01` | ConvNeXt-Small (`in22k_ft_in1k`) baseline | 288×384 (native) | 0.8946 | 0.839 | – |
| `ens4` | `exp01 + exp03 (PL) + exp07 (CLIP ConvNeXt-B) + exp08 (MD Crop)` | 288×384 (native) | 0.9024 | 0.854 | – |
| `exp10` | **EVA-02 Large** (`CLIP-2B → iNat21`) + LP-FT/LLRD + 14px şerit kesimi + Dual-View | 294×392 (native) | 0.9139 | 0.881 | – |
| `exp13` | **EVA-02 Large** (`iNat21`) + **Kamera-Kümeli `StratifiedGroupKFold(5)`** + Top-2 Soup | 294×392 (native) | 0.9143 | – | – |
| `HYBRID` | `0.70×EVA10x + 0.12×exp12_full + 0.18×ens4` | native + full | 0.9202 | 0.883 | **0.932** |
| `exp15` | **Donuk `DINOv2-Giant-Reg4` (1.1B, LVD-142M)** Multi-View (`full+crop+wide`) + LR & 3-Seed SWA-MLP | 294×392 (native) | 0.9066 | – | – |
| `exp16` | **5-Fold `DINOv2-Large-Reg4`** (`CLS+MeanPatch`) + LP-FT/LLRD + 3-View TTA | 294×392 (native) | **0.9178** | – | – |
| **`SAFE_GIANT` (Resmi Final #1)** | **`0.374×exp10 + 0.306×exp13 + 0.140×exp15(DINOv2-G) + 0.180×ens4`** *(log-olasılık)* | **%100 Native** | 0.9193 | **0.886** | **0.931** |
| `GIANT22` (Resmi Final #2) | `DINOv2-Giant` ağırlığı `%22` versiyonu | %100 Native | 0.9216 | 0.884 | 0.930 |
| `MEGA_HYBRID` | 5-aileli süper karışım (`EVA10x + DINOv2-L FT + DINOv2-G + exp12_full + ens4`) | Native + full | **0.9217** | 0.879 | **0.932** |

### Neden Eğitimler Colab Pro A100'de Yapıldı ve Kaggle'da Birleştirildi?
Resmi final çözümümüz (`SAFE_GIANT`, **Public `0.886` / Private `0.931`**) tek bir model değil, 7 farklı deneyin (`exp01`, `exp03`, `exp07`, `exp08`, `exp10`, `exp13`, `exp15`) ensemble'ıdır (**toplam 30 fold eğitim + MegaDetector v5a + 1.1B DINOv2-Giant özellik çıkarımı**):
- Yalnızca `exp10` ve `exp13` (`EVA-02 Large`, 10 fold) **Colab Pro A100-80GB** üzerinde bile ~2.6 saat sürerken, Kaggle'ın T4 GPU'sunda (~5–6× daha yavaş) **~14–15 saat** sürmektedir.
- Diğer 4 omurga (`exp01`, `exp03`, `exp07`, `exp08`: ~5–6 saat), `MegaDetector v5a` ve `DINOv2-Giant` (~1 saat) eklendiğinde tüm pipeline'ı tek oturumda Kaggle T4'te sıfırdan eğitmek **~20–22+ saat** gerektirmekte ve **Kaggle'ın 12 saatlik `Save & Run All` oturum limitini teknik olarak aşmaktadır**.
- Bu nedenle her bir modelin tam eğitim kodu ayrı Colab A100 notebook'ları olarak aşağıdaki GitHub deposunda eksiksiz paylaşılmıştır; bu Kaggle notebook'u ise üretilen OOF/Test olasılıklarını birleştirerek tüm 5-fold CV metriklerini canlı hesaplar ve resmi `submission.csv` dosyasını **1800/1800 birebir** yeniden üretir.

### Eğitim Kodları ve GitHub Deposu
- **GitHub Repo:** https://github.com/yusuf06p/seng460-serengeti-wildlife-classification
- **`exp01` (ConvNeXt-Small baseline):** https://github.com/yusuf06p/seng460-serengeti-wildlife-classification/blob/main/notebooks/01_convnext_small_colab.ipynb
- **`exp03` (ConvNeXt-Small + Pseudo-Label):** https://github.com/yusuf06p/seng460-serengeti-wildlife-classification/blob/main/notebooks/03_convnext_pl_colab.ipynb
- **`exp07` (CLIP ConvNeXt-Base):** https://github.com/yusuf06p/seng460-serengeti-wildlife-classification/blob/main/notebooks/07_convnext_b_clip_colab.ipynb
- **`exp08` (MegaDetector v5a Crop + ConvNeXt-Small):** https://github.com/yusuf06p/seng460-serengeti-wildlife-classification/blob/main/notebooks/08_megadetector_crop_colab.ipynb
- **`exp10` (EVA-02 Large iNat21 @ 294×392 + LP-FT/LLRD + Dual-View):** https://github.com/yusuf06p/seng460-serengeti-wildlife-classification/blob/main/notebooks/10_eva02_inat21_md_colab.ipynb
- **`exp11` & `exp12` (ConvNeXt-L & ViT-L DataComp iNat21):** https://github.com/yusuf06p/seng460-serengeti-wildlife-classification/blob/main/notebooks/11_convnext_l_inat21_colab.ipynb
- **`exp13` (EVA-02 Large @ 294×392 + Kamera-Kümeli GroupKFold + Soup):** https://github.com/yusuf06p/seng460-serengeti-wildlife-classification/blob/main/notebooks/12_eva02_camgkf_soup_colab.ipynb
- **`exp15` & `exp16` (Donuk DINOv2-Giant-Reg4 1.1B Probe + 5-Fold DINOv2-Large-Reg4 FT):** https://github.com/yusuf06p/seng460-serengeti-wildlife-classification/blob/main/notebooks/14_final_dinov2_suite_colab.ipynb

### Kurallara Uyum Notu
- Yalnızca herkese açık pretrained ağırlıklar (`timm`, HuggingFace, MegaDetector v5a) kullanıldı.
- Yarışma verisi dışında hiçbir Snapshot Serengeti / Snapshot Safari görüntüsü veya etiketi kullanılmadı; test seti elle etiketlenmedi.
''')

code(r'''
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss

CLASSES = ['empty', 'gazellegrants', 'gazellethomsons', 'hartebeest', 'impala', 'wildebeest']
C_ARR = np.array(CLASSES)
C2I = {c: i for i, c in enumerate(CLASSES)}

# Kaggle input veya yerel klasörden veri yollarını otomatik bul
def find_dataset_dir():
    for root in [Path('/kaggle/input'), Path('.')]:
        if root.exists():
            hits = list(root.rglob('folds_exp13_locked.csv'))
            if hits:
                return hits[0].parent
    raise FileNotFoundError(
        "Dataset bulunamadı! Lütfen 'Add Input' ile kaggle_final_dataset (OOF/Test CSV paketi) ekleyin."
    )

DATA_DIR = find_dataset_dir()
OUT_DIR = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('.')
print(f'Dataset klasörü bulundu : {DATA_DIR}')
print(f'Çıktı klasörü           : {OUT_DIR}')

# sample_submission.csv varsa resmi ID sırasını oradan doğrula
ss_hits = list(Path('/kaggle/input').rglob('sample_submission.csv')) if Path('/kaggle/input').exists() else []
if ss_hits:
    te_ids = pd.read_csv(ss_hits[0])['id'].values
    print(f'sample_submission.csv   : {ss_hits[0]} ({len(te_ids)} test görseli)')
else:
    te_ids = pd.read_csv(DATA_DIR / 'exp15_dinov2g_test.csv')['id'].values
    print(f'Test ID sırası (dataset): {len(te_ids)} test görseli')

folds_df = pd.read_csv(DATA_DIR / 'folds_exp13_locked.csv')
tr_ids = folds_df['id'].values
y_true = folds_df['label'].map(C2I).values
folds = folds_df['fold'].values
cam_grp = folds_df['cam_group'].values
iso_mask = (pd.Series(cam_grp).map(pd.Series(cam_grp).value_counts()).values == 1)

assert len(tr_ids) == 6000 and len(te_ids) == 1800
print(f'Train: {len(tr_ids)} (5 kamera-kümeli fold, {int(iso_mask.sum())} tekil-kamera karesi) | Test: {len(te_ids)}')
''')

code(r'''
def load_pair(prefix):
    o = pd.read_csv(DATA_DIR / f'{prefix}_oof.csv').set_index('id').loc[tr_ids, CLASSES].values
    t = pd.read_csv(DATA_DIR / f'{prefix}_test.csv').set_index('id').loc[te_ids, CLASSES].values
    assert np.isfinite(o).all() and np.isfinite(t).all()
    return o, t

P = {
    'exp01':     load_pair('exp01'),
    'exp03':     load_pair('exp03'),
    'exp07':     load_pair('exp07'),
    'exp08':     load_pair('exp08'),
    'exp10':     load_pair('exp10'),
    'exp12_f':   load_pair('exp12_full'),
    'exp13':     load_pair('exp13'),
    'exp15_dG':  load_pair('exp15_dinov2g'),
    'exp16_dL':  load_pair('exp16_dinov2l'),
}
P['ens4'] = tuple(sum(P[k][i] for k in ('exp01', 'exp03', 'exp07', 'exp08')) / 4.0 for i in (0, 1))

print('=== TEKİL MODELLERİN 5-FOLD OOF & YENİ-KAMERA PERFORMANSI ===')
rows = []
for k in ['exp01', 'exp08', 'ens4', 'exp10', 'exp12_f', 'exp13', 'exp15_dG', 'exp16_dL']:
    o = P[k][0]
    rows.append({
        'Model': k,
        'OOF Macro F1': round(float(f1_score(y_true, o.argmax(1), average='macro')), 4),
        'Singleton-Cam F1': round(float(f1_score(y_true[iso_mask], o[iso_mask].argmax(1), average='macro')), 4),
        'OOF LogLoss': round(float(log_loss(y_true, np.clip(o, 1e-6, 1.0))), 4),
    })
print(pd.DataFrame(rows).to_string(index=False))

print('\n=== OOF HATA KORELASYONU MATRİSİ (Pearson r — Düşük = Yüksek Çeşitlilik) ===')
corr_keys = ['exp10', 'exp13', 'exp15_dG', 'exp16_dL', 'ens4', 'exp12_f']
err_mat = np.column_stack([(P[k][0].argmax(1) != y_true).astype(float) for k in corr_keys])
print(pd.DataFrame(np.corrcoef(err_mat.T), index=corr_keys, columns=corr_keys).round(3))
''')

md(r'''
## 2. Final Log-Olasılık (Geometric) Ensemble ve `submission.csv` Üretimi
Ana çıktı `/kaggle/working/submission.csv`, resmi final seçimimiz olan **`SAFE_GIANT` (`Public 0.886 / Private 0.931`)** modelidir:
$$\log P_{\text{SAFE\_GIANT}} \propto 0.374 \log P_{\text{exp10}} + 0.306 \log P_{\text{exp13}} + 0.140 \log P_{\text{DINOv2-Giant}} + 0.180 \log P_{\text{ens4}}$$
''')

code(r'''
def geo_blend(spec):
    assert abs(sum(spec.values()) - 1.0) < 1e-9, f'Ağırlık toplamı 1 değil: {spec}'
    out = []
    for i in (0, 1):
        z = sum(w * np.log(np.clip(P[k][i], 1e-6, 1.0)) for k, w in spec.items())
        z = np.exp(z - z.max(1, keepdims=True))
        out.append(z / z.sum(1, keepdims=True))
    return out[0], out[1]

ENSEMBLES = {
    'SAFE_GIANT (Resmi Final #1: Pub 0.886 / Priv 0.931)': (
        {'exp10': 0.374, 'exp13': 0.306, 'exp15_dG': 0.140, 'ens4': 0.180},
        'submission.csv',
    ),
    'GIANT22    (Resmi Final #2: Pub 0.884 / Priv 0.930)': (
        {'exp10': 0.374 * (0.78 / 0.86), 'exp13': 0.306 * (0.78 / 0.86), 'exp15_dG': 0.220, 'ens4': 0.180 * (0.78 / 0.86)},
        'sub_giant22_0930.csv',
    ),
    'HYBRID     (Referans: Pub 0.883 / Priv 0.932)': (
        {'exp10': 0.385, 'exp13': 0.315, 'exp12_f': 0.120, 'ens4': 0.180},
        'sub_hybrid_0932.csv',
    ),
    'MEGA_HYB   (Referans: Pub 0.879 / Priv 0.932)': (
        {'exp10': 0.275, 'exp13': 0.225, 'exp16_dL': 0.180, 'exp15_dG': 0.080, 'exp12_f': 0.090, 'ens4': 0.150},
        'sub_mega_hybrid_0932.csv',
    ),
}

summary = []
main_oof = None
for name, (spec, fname) in ENSEMBLES.items():
    o, t = geo_blend(spec)
    if fname == 'submission.csv':
        main_oof = o
    sub = pd.DataFrame({'id': te_ids, 'label': C_ARR[t.argmax(1)]})
    assert len(sub) == 1800 and sub['id'].is_unique and sub['label'].isin(CLASSES).all()
    sub.to_csv(OUT_DIR / fname, index=False)
    summary.append({
        'Ensemble': name,
        'OOF Macro F1': round(float(f1_score(y_true, o.argmax(1), average='macro')), 4),
        'Singleton-Cam F1': round(float(f1_score(y_true[iso_mask], o[iso_mask].argmax(1), average='macro')), 4),
        'OOF LogLoss': round(float(log_loss(y_true, np.clip(o, 1e-6, 1.0))), 4),
        'Dosya': fname,
    })

print('=== FİNAL ENSEMBLE KARŞILAŞTIRMASI ===')
print(pd.DataFrame(summary).to_string(index=False))

sub_main = pd.read_csv(OUT_DIR / 'submission.csv')
print('\n=== ANA SUBMISSION DOĞRULAMA (/kaggle/working/submission.csv) ===')
print(f'Satır sayısı: {len(sub_main)} | Eksik değer: {int(sub_main.isna().sum().sum())}')
print('Test tahmin dağılımı:', sub_main['label'].value_counts().reindex(CLASSES).to_dict())
print(sub_main.head(10).to_string(index=False))

print('\n=== SAFE_GIANT (0.931) 5-FOLD OOF SINIF RAPORU & CONFUSION MATRIX ===')
print(classification_report(y_true, main_oof.argmax(1), target_names=CLASSES, digits=4))
print(pd.DataFrame(confusion_matrix(y_true, main_oof.argmax(1)), index=CLASSES, columns=CLASSES))
''')

md(r'''
## 3. Eğitim Pipeline'ları Referans Özeti (Colab Pro A100-80GB)
Aşağıdaki temel mimari ve hiperparametreler tüm modellerimizin eğitiminde kullanıldı (`RUN_TRAINING = False` olduğundan bu hücre Kaggle'da yeniden eğitim başlatmaz, yalnızca şeffaf kod referansı sunar):
- **Veri ön-işleme:** Alt `14px` kamera/tarih şeridi kesildi; `MegaDetector v5a` kutularıyla (`crops_v2.csv`, %56.6 kırpma oranı) hem tam kare hem yakınlaştırılmış hayvan kırpığı (`Dual-View`) oluşturuldu.
- **Native Çözünürlük Kuralı:** `384×288` kaynak görselleri yapay büyütmenin (`336×448`) yabancı kameralarda OOD düşüşü yarattığı deneysel olarak görüldü; final ensemble'daki tüm modeller **native `288×384` / `294×392`** ölçeğinde eğitildi.
- **Fine-Tuning Tarifi (`exp10`, `exp13`):** `eva02_large_patch14_clip_336.merged2b_ft_inat21` üzerinde **2 aşamalı LP-FT** (1 epoch omurga donuk head warmup `lr=1e-3`, ardından 8–9 epoch LLRD `0.92`, `lr=4e-5`, `head_lr=1.5e-4`, `AdamW wd=0.05`, `label_smoothing=0.1`, `bf16`), `exp13`'te **Kamera-Kümeli `StratifiedGroupKFold(5)`** ve **Top-2 Epoch Checkpoint Soup**.
- **Donuk Self-Supervised Probe (`exp15` — 0.883 → 0.886 sıçraması):** `vit_giant_patch14_reg4_dinov2.lvd142m` (`1.1B` param, omurga donuk) ile `full + crop + 1.28× wide` görüşlerinden `CLS || Mean(588 Patch)` (`3072` dim) + 7 dedektör tabular özniteliği çıkarıldı; `exp13` kamera-kümeli fold'ları üzerinde sızıntısız **Calibrated LR (`C=0.0015, 0.004`) + 3-Seed Cosine-SWA MLP** eğitildi.
''')

code(r'''
RUN_TRAINING = False  # Eğitimler Colab Pro A100-80GB'de tamamlanmıştır.

if RUN_TRAINING:
    # Referans konfigürasyon özeti (Colab Pro A100 eğitim scriptleri: notebooks/10, 12, 14)
    TRAINING_CONFIGS = {
        'exp10_eva02_inat21_md': dict(
            backbone='eva02_large_patch14_clip_336.merged2b_ft_inat21',
            img_size=(294, 392), folds='StratifiedKFold(5, seed=42)',
            schedule='1ep LP (1e-3) + 9ep LLRD(0.92, lr=4e-5, head=1.5e-4)',
            dual_view='0.75*crop + 0.25*full, hflip TTA',
        ),
        'exp13_eva02_camgkf_soup': dict(
            backbone='eva02_large_patch14_clip_336.merged2b_ft_inat21',
            img_size=(294, 392), folds='Camera-Grouped StratifiedGroupKFold(5, seed=2026)',
            schedule='1ep LP + 8ep LLRD(0.92) + Top-2 Checkpoint Soup (0.60/0.40)',
            dual_view='0.72*crop + 0.28*full, hflip TTA',
        ),
        'exp15_dinov2g_probe': dict(
            backbone='vit_giant_patch14_reg4_dinov2.lvd142m (frozen, CLS+MeanPatch=3072d)',
            img_size=(294, 392), folds='Locked exp13 Camera-Grouped 5 folds',
            views='full + crop + wide(1.28x) + hflip TTA + 7 detector tabular features',
            heads='0.50 * Multi-C LogisticRegression(0.0015, 0.004) + 0.50 * 3-Seed Cosine-SWA MLP',
        ),
    }
    print(TRAINING_CONFIGS)
''')

for c in cells:
    c["source"] = c["source"].splitlines(keepends=True)

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Kaggle Final Notebook üretildi:", out_path)
