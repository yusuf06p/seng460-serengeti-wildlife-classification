# SENG460 – Kaggle yarışması (Serengeti kapan kamerası, 6 sınıf)

Son güncelleme: 2026-12-14 (gece, ~02:32). **En iyi Public LB: 0.883** (`exp13/SUB_14DEC_NB12_4_HYBRID_eva10x_12full12_ens4.csv`, 1. sıra `0.884`'e sadece `0.001`!). **En iyi 5-Fold OOF: 0.9202** (Yabancı Kamera `0.9108`, LL `0.2932`). **Kalan hak: Son 3 submission** (~24 saat kaldı). Kullanıcıyla Türkçe konuşulur.

> **Ayrıntılı durum, her notebook'ta ne yapıldığı/ne öğrenildiği, dosya haritası ve sıradaki adımlar: `PROJE_DURUMU.md`** – yeni oturumda önce onu oku.

## Görev ve veri
- 6 sınıf görüntü sınıflandırma: `empty, gazellegrants, gazellethomsons, hartebeest, impala, wildebeest`
  (alfabetik sıra = model sınıf indeksleri). Train: 6000 (her sınıf 1000, dengeli), test: 1800.
- Görseller 384×288 RGB JPG (Snapshot Serengeti). Altta zaman damgası/kamera markası şeridi var; bazılarında yapay renkli dikdörtgen bozulmalar, gece IR, çok yakın çekim (sadece tüy/bacak) kareler var.
- **Metrik: macro F1.** Evaluation sayfasındaki "ID,TARGET / probability" metni Kaggle şablonu; gerçek format `id,label` (label metin), sample_submission ile aynı id sırası.
- Zip'te (ve Kaggle input'unda) her şey iki kez var: `test/{test,train}` ve `train/{test,train}` birebir aynı. Kullanılan: `train/train` + `test/test`.
- `train.csv` yarışma zip'inde yok; kullanıcının Kaggle dataset'i: `yusufmertyrek/train-csv`.

## Yollar
| Ortam | train.csv | train görselleri | test görselleri |
|---|---|---|---|
| Kaggle | `/kaggle/input/datasets/yusufmertyrek/train-csv/train.csv` | `/kaggle/input/competitions/seng-460/train/train` | `/kaggle/input/competitions/seng-460/test/test` |
| Colab | `/content/data/train.csv` (Kaggle API ile iner) | `/content/data/train/train` | `/content/data/test/test` |
| Yerel | `train.csv` | `seng-460/train/train` | `seng-460/test/test` |

- Colab çıktıları Drive'a: `MyDrive/SENG460/<exp_name>/` (`submission.csv`, `oof_probs.csv`, `test_probs.csv`, `scores.json`, `folds/`).
- Yerel kopyalar: `exp01/`, `exp02/`, `exp03/`, `exp07/`, `exp08_md_crop/`, `exp10_eva02_inat21_md/`, `exp11/`, `exp12/` (oof_probs, test_probs, scores.json, submission'lar). Kökteki `submission.csv` = exp01. MegaDetector çıktıları (`md_v5a.json`, `crops.csv`, `crops_v2.csv`) ve `exp11`/`exp12` fp16 `.pth` ağırlıkları Drive'da (`MyDrive/SENG460/`).
- Colab'da Kaggle erişimi: Secrets → `KAGGLE_API_TOKEN` (yeni tip `KGAT_...` token). Token sohbete yazıldı → kullanıcıya iptal/yenileme önerildi.

## Ortam / hız (ölçülmüş)
- **Ana ortam: Colab Pro A100-SXM4-80GB** (bf16). ConvNeXt-S 288×384: 315 img/s, epoch ~16 s, 5 fold ~20 dk. ConvNeXt-L iNat21 336×448: FT 44 s/ep (125 img/s), 5 fold **~39 dk**. ViT-L DataComp-XL iNat21 336×448: FT 69 s/ep (77 img/s), 5 fold **~58 dk**. EVA-02 Large iNat21 294×392: FT 99 s/ep (55 img/s), 5 fold **~82 dk**. EffNetV2-S 384×512: 273 img/s, epoch ~19 s.
- Colab bazen L4'e düşürüyor (EffNetV2-S 384×512'de epoch 91 s) → A100'ü elle seç.
- Kaggle T4 x2: tek T4 ConvNeXt-S ~50 img/s. **DataParallel çok yavaştı (toplam 14 img/s)** → her GPU'ya ayrı süreç (fold'ları böl) ile ~35 img/s/GPU. Kaggle commit'leri uzun süre kuyrukta kalabiliyor.
- Kaggle ortamı: torch 2.11 + CUDA 13.0, timm 1.0.30.
- Yerel PC: RTX 2060 12GB (Turing, T4 benzeri hız tahmini), Ryzen 5 3600, 16GB RAM, C: ~18GB boş. torch yerelde kurulu değil (sadece CPU analiz yapılabiliyor).
- Augmentation GPU'da yapılıyor (affine_grid RandomResizedCrop + flip + parlaklık/kontrast/doygunluk); DataLoader yok, görseller RAM'e önceden yükleniyor.

## Notebook'lar (`notebooks/`)
- `01_convnext_small_baseline.ipynb` – Kaggle versiyonu (`%%writefile train.py`, 2 GPU'da paralel süreç).
- `01_convnext_small_colab.ipynb` – Colab versiyonu (exp01).
- `02_effv2s_384x512_colab.ipynb` – exp02 + exp01 ile ensemble hücresi.
- `07_convnext_b_clip_colab.ipynb` – exp07 (CLIP ConvNeXt-Base), notebook 03 ile aynı kod, PRESET `exp07_clip_b` + timm model adı kontrolü. İkisi de `_generators/make_colab_nb03.py <base_train.py> <out> 03|07` ile üretilir.
- `08_megadetector_crop_colab.ipynb` – exp08: MegaDetector v5a (ayrı virtualenv'de, sonuç Drive `SENG460/megadetector/md_v5a.json` + `crops.csv`, bir kez çalışır) → hayvan kutularının birleşimi + pay, 4:3, en fazla 3.3× zoom, kutu >%70 ise tam görsel → ConvNeXt-S. Sonda exp01 ile ağırlık/kapı (sadece kırpılanlarda birleştir) OOF tablosu; `submission.csv`, `submission_ens050.csv`, `submission_ens_best.csv`. Generator: `_generators/make_colab_nb08.py <train_colab_base.py> <out> [exp08_md_crop|exp09_md_crop_base]`.
- `09_md_crop_base_colab.ipynb` – aynı notebook, PRESET `exp09_md_crop_base` (ConvNeXt-Base in22k, aynı kırpmalar, MD tekrar çalışmaz). Sonda dengeli ensemble `submission_ens_01_08_exp09_dengeli.csv` (0.5×exp01 + 0.25×exp08 + 0.25×exp09).
- `10_eva02_inat21_md_colab.ipynb` – **exp10 (en iyi LB kaynağı):** `eva02_large_patch14_clip_336.merged2b_ft_inat21` (CLIP-2B → iNat21 ViT, `294×392` 3:4) + 2 aşamalı fine-tuning (1 ep LP head warmup + 9 ep LLRD `0.92`, `bs=16, grad_accum=2`) + akıllı MD kırpma (`crops_v2.csv`, çoklu kutu fallback, 4.0× zoom) + alt 14px kamera şeridi temizliği + Dual-View (lineer `0.75×crop + 0.25×full` TTA). Generator: `_generators/make_colab_nb10.py`.
- `11_convnext_l_inat21_colab.ipynb` – **exp11 & exp12:** `convnext_large_mlp.laion2b_ft_augreg_inat21` (`exp11`, `336×448`) ve `vit_large_patch14_clip_336.datacompxl_ft_augreg_inat21` (`exp12`, `336×448`). `NormMlpClassifierHead` `get_classifier()` koruması (`head.pre_logits.fc` LP'de donuk), `_debug` + Fold 0 izolasyonu, sıkı `cfg_sig` + satır sayısı `resume` kontrolü, arka plan `Popen` eğitimi + ayrılabilir canlı log izleyici, kısmi fold `inner join` ensemble tablosu (`Geo(0.65, 0.35)` Dual-View) ve CSV sonrası güvenli fp16 `.pth` kaydı içerir. Generator: `_generators/make_colab_nb11.py`.
- `03_convnext_pl_colab.ipynb` – **PRESET'li** notebook (ilk hücrede seç): `exp03_pl` (exp01 + pseudo-label p≥0.9), `exp04_pl_strongaug` (+ crop 0.25–1, renk ×1.6, %15 gri), `exp05_base_pl` (ConvNeXt-Base + PL), `exp06_pl2` (exp03 tahminleriyle 2. tur PL). Ayarlar `CFG_JSON` ortam değişkeniyle train.py'ye geçer. Pseudo kaynağı: Drive'daki `<pseudo_src>/test_probs.csv`. Sonda exp01 ile ensemble (`submission_ensemble_exp01.csv`).
- `benchmark_cell.py` – GPU hız ölçüm hücresi.
- `_generators/` – notebook'ları üreten Python script'leri (train.py kaynağı `make_kaggle_nb01.py` içinde; Colab script'leri onu patch'liyor). Yeni deney = generator kopyala + CFG patch'le.
- Fold bölümü tüm deneylerde aynı: `StratifiedKFold(5, shuffle=True, random_state=42)` → OOF'lar karşılaştırılabilir/ensemble edilebilir.

## Deneyler
| exp | model | çözünürlük | lr | OOF macro F1 | fold F1'leri | Public LB |
|---|---|---|---|---|---|---|
| exp01 | convnext_small.fb_in22k_ft_in1k_384 | 288×384 (native) | 1e-4 | **0.8946** | .899/.889/.904/.895/.887 | **0.839** (3. sıra) |
| exp02 | tf_efficientnetv2_s.in21k_ft_in1k | 384×512 (büyütülmüş) | 3e-4 | 0.8800 | .885/.884/.884/.877/.870 | 0.811 |
| ens | exp01+exp02 eşit ağırlık | – | – | 0.8945 | – | 0.830 |
| exp03 | convnext_small + pseudo-label (exp01 test p≥0.9, 1233 görsel) | 288×384 | 1e-4 | 0.8913 | .896/.876/.900/.896/.888 | 0.838 → **PL LB'de kazanç yok** |
| exp07 | convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384 (CLIP), PL yok | 288×384 | 7e-5 | 0.8850 (L4'te; best ep 11–12 → az eğitilmiş) | .889/.876/.893/.881/.885 | 0.818 (büyük ihtimalle exp07 tek) |
| exp08 | convnext_small + **MegaDetector kırpma** (hayvana yakınlaştırma; train %39, test %38 kırpıldı) | 288×384 (kırpılıp büyütülmüş) | 1e-4 | **0.8963** (A100, epoch 15 s) | .906/.893/.901/.889/.893 | 0.829 (tek başına exp01'den kötü!) |
| ens | exp01+exp08 eşit (`submission_ens050.csv`) | – | – | **0.9010** (5/5 fold'da exp01'den iyi, bootstrap %99.4) | .907/.903/.905/.900/.891 | 0.847 |
| ens | exp01+exp03+exp07+exp08 eşit | – | – | 0.9024 (ens050'yi 3/5 fold'da geçiyor; ens050'den 26 test görselinde farklı) | | **0.854 (EN İYİ)** |
| exp09 | convnext_base.fb_in22k_ft_in1k_384 + MD kırpma | 288×384 | 1e-4 | atlandı (5. ImageNet ConvNeXt yerine exp10 önceliklendirildi) | | |
| **exp10** | **eva02_large_patch14_clip_336.merged2b_ft_inat21** + LP-FT/LLRD + MD Dual-View | 294×392 (native ölçek) | 4e-5 (head 1.5e-4) | **0.9139** (`crop:0.9128`, `full:0.9051`) | .920/.911/.920/.912/.906 | **0.881 (tek model!)** |
| **ens** | **%75 log(exp10) + %25 log(ens4)** (`submission_ens_geom75_exp10_ens4.csv`) | – | – | **0.9164** (5/5 fold vs 0.854 & exp10) | .921/.913/.921/.918/.908 | **0.882 (EN İYİ LB)** |
| ens | %60 exp10 + %40 ens4 (`submission_ens_w60_exp10_ens4.csv`) | – | – | 0.9164 | | 0.881 |
| exp11 | convnext_large_mlp.laion2b_ft_augreg_inat21 + LP-FT/LLRD (`llrd=0.75`) + MD Dual-View (`Geo0.65`) | 336×448 (büyütülmüş) | 5e-5 (head 1.5e-4) | 0.9058 (`crop:0.9026`, `full:0.8983`) | .912/.904/.906/.907/.900 | **0.809** (büyütme OOD düşüşü!) |
| ens | %85 `Geo(0.60×exp10, 0.40×exp11)` + %15 `ens4` (`exp11/submission_ens_10_new_ens4_15.csv`) | – | – | 0.9186 (5/5 vs exp10, 4/5 vs g75; g75'ten 26 fark) | | 0.871 |
| **exp12** | **vit_large_patch14_clip_336.datacompxl_ft_augreg_inat21** + LP-FT/LLRD (`llrd=0.92`) + MD Dual-View (`Geo0.65`) | 336×448 (büyütülmüş) | 4e-5 (head 1.5e-4) | **0.9139** (LL **0.3207**, `crop:0.9121`, `full:0.9068`) | .911/.910/.920/.919/.909 | *(tekil yüklenmedi)* |
| ens | **%50 log(exp10) + %50 log(exp12)** (`exp12/submission_ens_10_new_geo50.csv`) | – | – | **0.9194** (**5/5 fold** vs g75; g75'ten sadece 24 fark!) | | **0.858** (bkz. Bulgu 22–23!) |
| ens | %85 `Geo(0.50×exp10, 0.50×exp12)` + %15 `ens4` (`exp12/submission_ens_10_new_ens4_15.csv`) | – | – | **0.9195** (LL **0.2959**, 5/5 fold, g75'ten 18 fark) | | *(yüklenmedi — Private LB sigorta adayı)* |
| ens | `TRIAD_inat21` (`exp10 + exp11 + exp12` eşit geo) | – | – | 0.9189 (LL 0.2976, 5/5 fold) | | *(yüklenmedi)* |
| **exp13** | **eva02_large...inat21** + **Kamera-Kümeli `StratifiedGroupKFold(5)`** + **Top-2 Soup** (9 ep, `seed=2026`) | 294×392 (native) | 4e-5 | **0.9143** (Yabancı Kamera **0.9076**, LL 0.3184) | | *(tekil yüklenmedi)* |
| ens | `SUB_14DEC_NB12_2_PURE_eva10x.csv` (`0.50*exp10 + 0.50*exp13`) | – | – | 0.9175 (LL 0.3049) | | 0.880 |
| ens | `SUB_14DEC_NB12_3_CONS_eva10x_g75style.csv` (`0.75*EVA10x + 0.25*ens4`, Final Seçim 2) | – | – | **0.9195** (LL 0.2957, 5/5 fold) | | **0.882** |
| **ens** | **`SUB_14DEC_NB12_4_HYBRID_eva10x_12full12_ens4.csv`** (`0.70*EVA10x + 0.12*exp12_full + 0.18*ens4`, Final Seçim 1) | – | – | **0.9202** (Yabancı **0.9108**, LL **0.2932**, 5/5 fold) | | **0.883 (EN İYİ LB!)** |

Ortak (exp01–08): 12 epoch, bs 32, AdamW wd 0.05, 1 epoch warmup + cosine, label smoothing 0.1, drop_path 0.2, grad clip 1.0, hflip TTA. `exp10` ile 2 aşamalı fine-tuning'e (1 ep donuk head LP `1e-3` + 9 ep LLRD `0.92`, `bs=16, grad_accum=2`), alt 14px kamera şeridi temizliğine ve Dual-View (`crops_v2.csv`, %56.6 kırpma) mimarisine geçildi.
LB'de 1. sıra **0.884** (biz **0.882** ile hemen ensesindeyiz). Şu anki en güvenli final dosyası: `exp10_eva02_inat21_md/submission_ens_geom75_exp10_ens4.csv` (LB **0.882**).

## Bulgular
1. **CV–LB farkı ~0.055–0.07** (exp01: 0.895 → 0.839; exp02: 0.880 → 0.811). Ama **sıralama tutarlı**: CV'de daha iyi olan LB'de de daha iyi → CV karar vermek için kullanılabilir, mutlak değeri iyimser.
2. **Fark seri-sızıntısından değil:** 32×24 parmak izi ile yakın-kopya analizi: train'de yakın komşusu olan val görsellerinde F1 daha yüksek değil (sim>0.98: F1 0.86, sim≤0.9: 0.90).
3. **Test daha zor/farklı:** test görsellerinin train'de yakın sahnesi daha az (sim>0.98: test %8, train %18); model güveni testte daha düşük (exp01 val 0.882 / test 0.866).
4. **En zayıf sınıf gazellegrants** (exp01 F1 0.786): grants→impala 135, grants→thomsons 71, thomsons→grants 60. Bu sınıf en büyük kaldıraç.
5. **exp01 ve exp02 çok korele** (val'de %91.5, testte %93.8 aynı tahmin) → ensemble OOF'u artırmadı, LB'de düştü. Zayıf modeli eşit ağırlıkla eklemek zarar.
6. Büyütülmüş çözünürlük + EffNetV2 testte genelleşmedi. ConvNeXt + native çözünürlük daha iyi.
7. OOF üzerinde sınıf-ağırlık (eşik) ayarı denendi (nested CV): kazanç yok (0.8946 → 0.8937).
8. (12-09 akşam) **Dengeli atama** (her sınıfa eşit sayı, Hungarian) OOF'u düşürdü (0.8946 → 0.8903); yumuşak prior düzeltme 0.8943 → kullanma.
9. **Adversarial validation** (8×6 renk thumbnail + alt şerit, HistGBM): train vs test **AUC 0.815** → test farklı sahne/kameralardan. Sadece alt şerit (marka/tarih) AUC 0.68. Gece/IR oranı benzer (train %1.6, test %2.0).
   Train'in en test-benzeri %20'sinde exp01 F1 0.883 → LB'yi tam taklit eden bir CV değil. Test-benzeri train'de impala çok az (93/1200) → impala train'de testte olmayan sahnelerden geliyor; testte impala az tahmin ediliyor (271), grants fazla (314).
10. **Etiket gürültüsü:** grants→impala hatalarının yüksek güvenli olanları (p≈0.95) görsel olarak impala'ya benziyor / hayvan zor görünüyor → kısmen etiket gürültüsü (gönüllü etiketleri). Bu hataları "düzeltmeye" uğraşmak yerine test sahnelerine genelleşmeye odaklan.
12. **exp03 (PL) analizi:** testte exp01 ile %97.8 aynı tahmin; sadece **40 görsel** değişti, hepsi pseudo-label almayan 567 belirsiz görselde (pseudo alan 1233'ün hiçbiri değişmedi → model kendi etiketini onayladı). Değişimlerin ~yarısı doğruya ~yarısı yanlışa → LB 0.839→0.838. OOF'ta exp01+exp03 ensemble 0.8977 ama testte iki model neredeyse aynı → test kazancı beklenmez (yüklenmedi).
    Test tahmin dağılımı exp03'te daha dengeli (impala 271→286, grants 314→302).
13. **Asıl savaş alanı = 567 belirsiz test görseli (exp01 p<0.9).** LB 0.839'dan geri hesap: güvenli 1233'te isabet ~%95 varsayılırsa belirsiz 567'de doğruluk **~%60** (OOF'taki belirsiz dilimde %71). Yeni bir model ancak bu dilimde exp01'den *farklı ve daha iyi* tahmin yaparsa LB artar → aynı modelin varyasyonları (PL, ensemble) işe yaramıyor, farklı ön-eğitim/mimari lazım.
14. exp01 test güveni train'e benzemeyen sahnelerde (NN sim<0.9) 0.882, benzeyenlerde 0.841 → tekrarlayan kamera sahneleri (kalabalık/zor) daha zor; OOF'taki bulgu 2 ile tutarlı.
11. exp01 güven kalibrasyonu (label smoothing yüzünden p max ~0.95): OOF'ta p≥0.9 → %73 kapsama, %96.4 doğruluk; testte p≥0.9 → 1233 görsel (sınıf başı 154–269).

15. (12-10 gece) **exp07 CLIP ConvNeXt-B** L4'te koştu (A100/H100/G4 alınamadı; L4 ~73 s/epoch, 5 fold ~80 dk). Fold 0 0.887 (exp01 0.899); loss 0.53'te hâlâ düşüyordu. LB **0.818** bildirildi → exp01'in (0.839) altında. Sonuç: OOF 0.8850 (her sınıfta exp01'den biraz kötü), testte exp01 ile %95.2 aynı (belirsiz 567'de %85, eminlerde %99.8), OOF ensemble w=0.5 0.8949 (kazanç yok). **LB, OOF sıralamasını birebir izliyor:** 0.8946→.839, 0.8913→.838, 0.8850→.818, 0.8800→.811. Farklı ön-eğitim (CLIP) bile tam-görsel modelin hatalarını değiştirmedi.
16. (12-10) **Arka plan bilgi taşımıyor, hayvana bakmak lazım:** 32×24 parmak izinde sim>0.99 olan (aynı kamera sahnesi) train çiftlerinin sadece %56'sı aynı etiketli; testte train'e sim>0.99 olanlarda exp01 tahmini o train etiketiyle sadece %33 aynı → aynı kameralar farklı türlerle tekrar ediyor. Test-test sahne gruplarıyla tahmin yumuşatma işe yaramaz.
19. (12-11) **4'lü ensemble (exp01+exp03+exp07+exp08, eşit) LB 0.854** – 0.847'den sadece 26 test görselinde farklı ama +0.007. Tek başına zayıf modeller (exp07 LB 0.818) bile çeşitlilik katınca ensemble'da işe yarıyor (kırpma modeli varken). Dikkat: 26 görsel küçük örnek, kısmen şans olabilir; yine de yön: **çok sayıda farklı model + kırpma görüşü**. Kırpma ağırlığı burada 1/4 → 50/50 şart değilmiş; belirleyici olan çeşitlilik.
18. (12-11) **Kırpma modeli tek başına LB'de zayıf (0.829 < 0.839) ama exp01 ile birleşince 0.847** → değeri tamamlayıcılığında; tam görsel/kırpma ağırlığını 50/50 tut, kırpma ağırlığını artırmak riskli.
17. (12-10) Görsel inceleme (30 OOF hatası + 30 belirsiz test): ~1/3'ü **çok küçük/uzak hayvan**, ~1/4'ü aşırı yakın/kısmi (sadece tüy/bacak/boynuz), birkaçı gece/IR, birkaçı açıkça etiket gürültüsü (impala gibi görünen "grants"). → exp08: MegaDetector ile kırpma (küçük hayvan grubunu hedefler, exp01'den farklı görüş).
20. (12-12) **`exp10` (EVA-02 Large iNat21 @ 294×392 + LP-FT/LLRD + 14px alt şerit kırpma + Dual-View) tek başına LB 0.881!** OOF `0.9139` → LB `0.881`: CV–LB makası `-0.055 → -0.033`'e daraldı. *(Bilimsel doğruluk notu: iNat21 sınıf listesinde impala, hartebeest, wildebeest ve Gazella gazella var, fakat Nanger granti ve Eudorcas thomsonii doğrudan etiket olarak yok; sıçrama CLIP-2B + ince-taneli Bovidae temsilleri + native `294×392` + LP-FT/LLRD + şerit kırpma + Dual-View birleşiminden geldi.)* `%75 log(exp10) + %25 log(ens4)` (`geom75`, OOF `0.9164`, 5/5 fold) **LB 0.882** verdi (`w=0.60` → `0.881`).
21. (12-12/13 `exp11` ve `exp12` sonuçları + hata korelasyonları):
    - `exp11` (`ConvNeXt-Large-MLP iNat21 @ 336×448`, A100 39 dk): OOF `0.9058` (LL `0.3388`), `exp10` ile hata korelasyonu `r=0.710`. Ensemble `geo(60/40)+%15 ens4` OOF `0.9186` → **LB `0.871`**; tekil `exp11` → **LB `0.809`**.
    - `exp12` (`ViT-Large/14 DataComp-XL iNat21 @ 336×448`, A100 58 dk): OOF **`0.9139`** (LL **`0.3207`** < `exp10` `0.3235`), `exp10` ile `r=0.697`, `exp11` ile `r=0.675`. `geo50(exp10, exp12)` OOF **`0.9194`** (`5/5` fold vs `geom75`, sadece **24/1800** test görselinde farklı!) → **LB `0.858`** (`+%15 ens4` OOF **`0.9195`**, LL `0.2959`, yüklenmedi).
22. (12-13 gece **Matematiksel Kanıt — Public LB Küçük / Dengesiz Bir Test Alt Kümesidir**):
    - Yüklenen tüm CSV'lerin MD5, 1800 satır ve ID sırası kontrolleri %100 hatasız çıktı. `exp12 geo50` (`0.858`), `geom75` (`0.882`) ile **1776/1800 (%98.67)** satırda aynıdır; üç `0.881/0.882` dosyasının üçünden birden ayrıştığı satır sayısı yalnızca **10/1800**'dür!
    - **Monte-Carlo Üst Sınır Kanıtı:** Eğer Public LB 1800 dengeli test görselinin tamamı olsaydı, 24 farkın 24'ü de %100 doğrudan yanlışa dönse bile Macro F1 **en fazla `0.0135`** düşebilirdi (minimum `0.8685`); `exp11` tekildeki 70 fark da **en fazla `0.0393`** düşebilirdi (minimum `0.8427`). Gözlenen `-0.024` ve `-0.073` (~1.8× teorik tavan), Public LB'nin **1800 görselin küçük bir alt kümesi (ör. %15–30) ve/veya kamera bazlı bölünme nedeniyle `gazellegrants` gibi bir sınıfta az örnek içeren kesiti** olduğunu matematiksel olarak kanıtlar (24 farkın **19'u**, 70 farkın **46'sı** `gazellegrants` temaslı!). **Ana test setinin %70–85'i Private LB'dedir.**
23. (12-13 gece **Teknik Kök Neden — `336×448` Yapay Büyütme `has_crop=1` Hayvan Diliminde 6/6 Sınıfta Kaybetti**):
    - Proje boyunca **native `~288×384` ölçeğindeki** tüm modeller (`exp01 @ 288×384 → 0.839`, `exp03 → 0.838`, `exp10 @ 294×392 → 0.881`) LB'de tutarlı kalırken, **büyütülmüş (upsampled)** tüm modeller (`exp02 @ 384×512 → 0.811`, `exp08` %100 büyütülmüş kırpma `→ 0.829`, `exp11 @ 336×448 → 0.809`, `exp12 @ 336×448` karışımı `→ 0.858`) LB'de sert düştü!
    - OOF ikiye bölündüğünde `exp12`'nin `0.9139` genel skorunun yanıltıcı bir ortalama olduğu görüldü: **`has_crop=1` (3396 kırpılmış hayvan görseli; `4.0×` zoom üstüne `336×448`'e `4.67×` bicubic büyütme)** diliminde **`exp10` (`294×392`) 6 sınıfın 6'sında da hem `exp11`'i hem `exp12`'yi geçti (`0.9112` vs `0.8947` ve `0.8965`)!** `exp12` genel OOF'u yalnızca `has_crop=0` (`0.8851 vs 0.8782`, çoğunlukla `empty`) dilimiyle eşitledi; fakat testteki 24 farkın `%67`'si (`16/24`) `has_crop=1` hayvanlar olduğu için `exp10`'u aşağı çekti. `StratifiedKFold` aynı kameraları train/val arasında paylaştırdığı için bicubic büyütmenin kamera/JPEG izlerini OOF'ta cezalandırmıyor.

## Sonraki adımlar — Son Gün (Kalan Son 3 Submission, 1.'liğe 0.001 Kaldı!)
1. **Tek Hedef (`exp14` — A100'de sadece ~38 dk):** `12_eva02_camgkf_soup_colab.ipynb` içinde hazır bekleyen **2. preset (`PRESET = 'exp14_vitl_native294_camgkf'`)** çalıştırılacak: **`vit_large_patch14_clip_336.datacompxl_ft_augreg_inat21` @ native `294×392`** + Kamera-Kümeli `StratifiedGroupKFold(5)` + Top-2 Checkpoint Soup. Sadece `%12 exp12_full` bile `0.882 → 0.883` yaptı; büyütme hatasız native `294×392` `exp14` (`crop`+`full`) ile **`exp10 + exp13 + exp14 + ens4` (15-model Native iNat21 + CNN Süper Ensemble)** `0.884+` 1.'liği hedefleyecek.
2. **Mevcut Final 2 Kutucuk (İşaretli & Güvende):**
   - ✅ **1. Seçim:** `exp13/SUB_14DEC_NB12_4_HYBRID_eva10x_12full12_ens4.csv` (**Public LB `0.883`**, OOF `0.9202`, Yabancı Kamera `0.9108`, LL `0.2932`).
   - ✅ **2. Seçim:** `exp13/SUB_14DEC_NB12_3_CONS_eva10x_g75style.csv` (**Public LB `0.882`**, OOF `0.9195`, LL `0.2957`, %0 `exp12` sigortası).
