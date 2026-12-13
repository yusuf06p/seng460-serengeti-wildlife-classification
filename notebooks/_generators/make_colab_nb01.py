import json, sys

kaggle_nb, out_path = sys.argv[1], sys.argv[2]
nb_k = json.load(open(kaggle_nb, encoding='utf-8'))
src = ''.join([c for c in nb_k['cells'] if c['cell_type'] == 'code'][0]['source'])
assert src.startswith('%%writefile /kaggle/working/train.py\n')
src = src.split('\n', 1)[1]

def patch(old, new, count=1):
    global src
    assert src.count(old) == count, (old, src.count(old))
    src = src.replace(old, new)

# 1) yollar ortam değişkeninden (varsayılan Kaggle)
patch("TRAIN_CSV = '/kaggle/input/datasets/yusufmertyrek/train-csv/train.csv'",
      "TRAIN_CSV = os.environ.get('TRAIN_CSV', '/kaggle/input/datasets/yusufmertyrek/train-csv/train.csv')")
patch("TRAIN_DIR = '/kaggle/input/competitions/seng-460/train/train'",
      "TRAIN_DIR = os.environ.get('TRAIN_DIR', '/kaggle/input/competitions/seng-460/train/train')")
patch("TEST_DIR  = '/kaggle/input/competitions/seng-460/test/test'",
      "TEST_DIR  = os.environ.get('TEST_DIR', '/kaggle/input/competitions/seng-460/test/test')")
patch("OUT_DIR   = '/kaggle/working'",
      "OUT_DIR   = os.environ.get('OUT_DIR', '/kaggle/working')")
patch("    ss_files = glob.glob('/kaggle/input/competitions/seng-460/sample_submission.csv') or \\\n",
      "    ss_files = [p for p in [os.environ.get('SAMPLE_SUB', '')] if p and os.path.exists(p)] or \\\n"
      "               glob.glob('/kaggle/input/competitions/seng-460/sample_submission.csv') or \\\n")
# 2) hassasiyet: A100/L4 (sm80+) -> bf16, T4 -> fp16 + GradScaler
patch("DEVICE    = 'cuda'\n", "DEVICE    = 'cuda'\nAMP_DTYPE = torch.float16   # __main__ içinde GPU'ya göre ayarlanır\n")
patch("torch.autocast('cuda', dtype=torch.float16)", "torch.autocast('cuda', dtype=AMP_DTYPE)", count=2)
patch("scaler = torch.amp.GradScaler('cuda')", "scaler = torch.amp.GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))")
patch("    torch.backends.cudnn.benchmark = True\n",
      "    torch.backends.cudnn.benchmark = True\n"
      "    torch.backends.cuda.matmul.allow_tf32 = True\n"
      "    torch.backends.cudnn.allow_tf32 = True\n"
      "    if torch.cuda.get_device_capability(0)[0] >= 8:\n"
      "        AMP_DTYPE = torch.bfloat16\n")
patch("    print(f'{tag} başladı | {torch.cuda.get_device_name(0)} | folds {args.folds}', flush=True)",
      "    print(f'{tag} başladı | {torch.cuda.get_device_name(0)} | {AMP_DTYPE} | folds {args.folds}', flush=True)")

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# SENG460 | Notebook 01 (Colab): ConvNeXt-Small baseline (5-fold)

Kaggle versiyonuyla **aynı model, aynı fold'lar, aynı ayarlar**. Tek fark: tek GPU, A100/L4'te bf16.

**Başlamadan önce:**
1. *Runtime → Change runtime type → **A100 GPU*** (yoksa L4).
2. Veri için iki yoldan biri:
   - **Kaggle API (hızlı, önerilen):** Kaggle → Settings → API → *Create New Token*.
     Colab'da soldaki 🔑 **Secrets** paneline ekle: `KAGGLE_USERNAME` + `KAGGLE_KEY` (kaggle.json içindekiler)
     **veya** yeni tip token ise `KAGGLE_API_TOKEN`. "Notebook access" anahtarını aç.
   - **Drive:** `seng-460.zip` ve `train.csv` dosyalarını `MyDrive/SENG460/` klasörüne yükle.
3. *Runtime → Run all*. Çıktılar **Drive'a** yazılır: `MyDrive/SENG460/exp01_convnext_small/`
   (her fold sonunda `submission.csv` güncellenir, oturum kapansa da kaybolmaz).
""")

code(r'''
import os, glob, shutil, subprocess, sys
from google.colab import drive
drive.mount('/content/drive')

DRIVE_DIR = '/content/drive/MyDrive/SENG460'
OUT_DIR   = f'{DRIVE_DIR}/exp01_convnext_small'
DATA      = '/content/data'
os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(DATA, exist_ok=True)

!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install -U timm kaggle
''')

code(r'''
# ---- Veri: önce Kaggle API, olmazsa Drive ----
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
        print('Drive zip kullanılıyor')
        shutil.copy(f'{DRIVE_DIR}/seng-460.zip', '/content/seng-460.zip')
    elif has_api:
        print('Kaggle API ile indiriliyor')
        !kaggle competitions download -c seng-460 -p /content
    else:
        raise RuntimeError('Veri yok: Secrets\'a Kaggle token ekle veya MyDrive/SENG460/seng-460.zip yükle.')
    # zip'te her şey iki kez var; sadece gerekenleri aç
    !unzip -q -o /content/seng-460.zip 'train/train/*' 'test/test/*' 'sample_submission.csv' -d {DATA}

if not glob.glob(f'{DATA}/**/train.csv', recursive=True):
    if os.path.exists(f'{DRIVE_DIR}/train.csv'):
        shutil.copy(f'{DRIVE_DIR}/train.csv', f'{DATA}/train.csv')
    else:
        !kaggle datasets download -d yusufmertyrek/train-csv -p {DATA} --unzip

TRAIN_CSV = glob.glob(f'{DATA}/**/train.csv', recursive=True)[0]
n_tr, n_te = len(os.listdir(f'{DATA}/train/train')), len(os.listdir(f'{DATA}/test/test'))
print('train.csv:', TRAIN_CSV, '| train imgs:', n_tr, '| test imgs:', n_te)
assert n_tr == 6000 and n_te == 1800, 'Görsel sayıları beklenenden farklı!'
''')

code("%%writefile /content/train.py\n" + src)

code(r'''
DEBUG = False   # True: 2 epoch hızlı test
os.environ.update(TRAIN_CSV=TRAIN_CSV, TRAIN_DIR=f'{DATA}/train/train', TEST_DIR=f'{DATA}/test/test',
                  SAMPLE_SUB=f'{DATA}/sample_submission.csv', OUT_DIR=OUT_DIR)
shutil.rmtree(f'{OUT_DIR}/folds', ignore_errors=True)   # eski çalıştırmanın fold dosyalarını temizle
flag = '--debug' if DEBUG else ''
!python -u /content/train.py --folds 0 1 2 3 4 --tag [COLAB] {flag}
''')

md("## Sonuçlar")

code(r'''
import json, numpy as np, pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
sys.path.insert(0, '/content')
import importlib, train; importlib.reload(train)
scores = train.merge_outputs()
print(json.dumps({k: v for k, v in scores.items() if k != 'cfg'}, indent=1))

oof = pd.read_csv(f'{OUT_DIR}/oof_probs.csv')
classes = scores['classes']
pred = np.array(classes)[oof[classes].values.argmax(1)]
print(classification_report(oof['label'], pred, digits=4))
print(pd.DataFrame(confusion_matrix(oof['label'], pred, labels=classes), index=classes, columns=classes))

sub = pd.read_csv(f'{OUT_DIR}/submission.csv')
assert len(sub) == 1800 and sub['label'].isin(classes).all()
print(sub['label'].value_counts())
print('Drive:', OUT_DIR, sorted(os.listdir(OUT_DIR)))
''')

code(r'''
# İstersen direkt bilgisayara indir
from google.colab import files
files.download(f'{OUT_DIR}/submission.csv')
''')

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
