# SENG460 – Proje durumu ve deney geçmişi (ayrıntılı)

Son güncelleme: 2026-12-14 (~02:32). Bu dosya, projeye yeni başlayan bir agent ya da kişinin **neyin denendiğini, neyin işe yaradığını
ve sıradaki adımı** tek yerden öğrenmesi ve yarışma sonunda **sınıf içi sunum / proje raporunu** doğrudan buradan çıkarabilmesi için yazıldı. Kısa özet ve kurallar `CLAUDE.md`'de; `exp11/exp12` ortak hakemlik tartışması ve sonuçları `CLAUDE_ANALIZ.md`'de.
Kullanıcıyla **Türkçe** konuşulur.

---

## 1. Tek bakışta durum

| | |
|---|---|
| Görev | Snapshot Serengeti kapan kamerası görselleri, 6 sınıf: `empty, gazellegrants, gazellethomsons, hartebeest, impala, wildebeest` |
| Veri | Train 6000 (sınıf başı 1000, dengeli), test 1800, hepsi 384×288 JPG |
| Metrik | Macro F1, submission formatı `id,label` (label metin olarak, sample_submission ile aynı id sırası) |
| **En iyi public LB** | **0.883 (YENİ REKOR!)**: `0.70×log(EVA10x [exp10+exp13]) + 0.12×log(exp12_full) + 0.18×log(ens4)` (`SUB_14DEC_NB12_4_HYBRID_eva10x_12full12_ens4.csv`) |
| En iyi dosya | `exp13/SUB_14DEC_NB12_4_HYBRID_eva10x_12full12_ens4.csv` (Final Seçim 2: `exp13/SUB_14DEC_NB12_3_CONS_eva10x_g75style.csv`, LB **0.882**, OOF `0.9195`) |
| En yüksek 5-Fold OOF | **0.9202** (Yabancı Kamera **0.9108**, LogLoss **0.2932**) — aynı `0.883` lider dosyası! |
| Rakipler | LB'nin en üstü 0.884 (**1. sıraya sadece 0.001 kaldı!**) |
| Kalan Hak | **Son 3 submission kaldı** (12-14 02:30'da sıfırlandı; yarışma bitimine ~24 saat var) |
| Ortam | Colab Pro A100-SXM4 (40GB/80GB, bf16). Yerel PC: RTX 2060 12GB (CPU analizleri yerelde yapılıyor) |

**LB'nin gelişimi:** 0.839 (exp01) → 0.847 (exp01+exp08) → 0.854 (01+03+07+08) → **0.881** (exp10 tek) → **0.882** (geom75) → *[336×448 denemeleri: 0.871 / 0.809 / 0.858]* → **0.883** (`exp13` Kamera-Kümeli `GroupKFold` + Checkpoint Soup hibrit, OOF **0.9202**!).

---

## 2. Bütün deneyler ve submission'lar

| Deney | Notebook | Ne yapıldı | OOF macro F1 | Public LB |
|---|---|---|---|---|
| exp01 | `01_convnext_small_colab.ipynb` (Kaggle versiyonu `01_convnext_small_baseline.ipynb`) | ConvNeXt-S in22k, native 288×384 | 0.8946 | 0.839 |
| exp02 | `02_effv2s_384x512_colab.ipynb` | EfficientNetV2-S, 384×512'ye büyütülmüş | 0.8800 | 0.811 |
| ens | (notebook 02'nin ensemble hücresi) | exp01 + exp02 eşit | 0.8945 | 0.830 |
| exp03 | `03_convnext_pl_colab.ipynb` | exp01 + pseudo-label (exp01 test p≥0.9 → 1233 görsel) | 0.8913 | 0.838 |
| exp07 | `07_convnext_b_clip_colab.ipynb` | CLIP (LAION-2B) ConvNeXt-Base, lr 7e-5, L4'te eğitildi | 0.8850 | 0.818 |
| exp08 | `08_megadetector_crop_colab.ipynb` | **MegaDetector ile hayvanı kırp/yakınlaştır → ConvNeXt-S** | 0.8963 | 0.829 |
| ens | notebook 08 son hücresi | exp01 + exp08 eşit (`submission_ens050.csv`) | 0.9010 | 0.847 |
| **ens** | yerelde üretildi | **exp01 + exp03 + exp07 + exp08 eşit** | 0.9024 | **0.854** |
| exp09 | `09_md_crop_base_colab.ipynb` | ConvNeXt-Base in22k, kırpılmış görsellerle | – | atlandı (5. ImageNet ConvNeXt yerine exp10'a geçildi) |
| **exp10** | `10_eva02_inat21_md_colab.ipynb` | **EVA-02 Large (CLIP-2B → iNat21 ViT, 294×392) + LP-FT/LLRD + 14px şerit kırpma + MD Dual-View** | **0.9139** | **0.881** |
| **ens** | yerelde üretildi (`submission_ens_geom75_exp10_ens4.csv`) | **%75 log(exp10) + %25 log(ens4)** (5/5 fold) | **0.9164** | **0.882 (EN İYİ LB)** |
| ens | yerelde üretildi (`submission_ens_w60_exp10_ens4.csv`) | %60 exp10 + %40 ens4 | 0.9164 | 0.881 |
| exp11 | `11_convnext_l_inat21_colab.ipynb` | ConvNeXt-Large-MLP (LAION-2B → iNat21 CNN, **336×448** büyütülmüş) + LP-FT/LLRD + MD Dual-View (`Geo0.65`) | 0.9058 | **0.809** (büyütme OOD düşüşü!) |
| ens | notebook 11 (`exp11/submission_ens_10_new_ens4_15.csv`) | %85 `Geo(0.60×exp10, 0.40×exp11)` + %15 `ens4` (5/5 fold vs exp10) | 0.9186 | 0.871 |
| **exp12** | `11_convnext_l_inat21_colab.ipynb` (2. preset) | ViT-Large/14 (DataComp-XL → iNat21 ViT, **336×448** büyütülmüş) + LP-FT/LLRD + MD Dual-View (`Geo0.65`) | **0.9139** (LL 0.3207) | *(tekil yüklenmedi)* |
| ens | notebook 11 (`exp12/submission_ens_10_new_geo50.csv`) | **%50 log(exp10) + %50 log(exp12)** (**5/5 fold** vs geom75, sadece 24/1800 fark!) | **0.9194** | **0.858** (bkz. adli analiz!) |
| ens | notebook 11 (`exp12/submission_ens_10_new_ens4_15.csv`) | %85 `Geo(0.50×exp10, 0.50×exp12)` + %15 `ens4` (5/5 fold, en yüksek OOF & en düşük LL 0.2959) | **0.9195** | *(yüklenmedi — Private LB sigorta adayı)* |
| ens | notebook 11 (`exp12/submission_ens_triad_inat21.csv`) | 3'lü iNat21 eşit geometrik ortalama (`exp10 + exp11 + exp12`, 5/5 fold) | 0.9189 | *(yüklenmedi)* |
| **exp13** | `12_eva02_camgkf_soup_colab.ipynb` | **EVA-02 Large iNat21 @ native 294×392** + **Kamera-Kümeli `StratifiedGroupKFold(5)`** + **Top-2 Checkpoint Soup** (9 ep, A100-40GB ~80 dk) | **0.9143** (Yabancı Kamera **0.9076**, LL 0.3184) | *(tekil yüklenmedi)* |
| ens | notebook 12 (`exp13/SUB_14DEC_NB12_2_PURE_eva10x.csv`) | `0.50×log(exp10) + 0.50×log(exp13)` (saf 10-model EVA-02, eski CNN'siz) | 0.9175 (LL 0.3049) | 0.880 |
| ens | notebook 12 (`exp13/SUB_14DEC_NB12_3_CONS_eva10x_g75style.csv`) | `%75 log(exp10+exp13) + %25 log(ens4)` (5/5 fold, %100 native, Final Seçim 2) | **0.9195** (LL 0.2957) | **0.882** |
| **ens** | **notebook 12 (`exp13/SUB_14DEC_NB12_4_HYBRID_eva10x_12full12_ens4.csv`)** | **`%70 EVA10x (exp10+exp13) + %12 exp12_full (kırpmasız) + %18 ens4`** (5/5 fold, Final Seçim 1) | **0.9202** (Yabancı Kamera **0.9108**, LL **0.2932**) | **0.883 (EN İYİ LB!)** |

(exp04, exp05 ve exp06 sadece notebook 03'te preset olarak var, hiç çalıştırılmadı.)

Bütün deneylerde ortak ayarlar:
- `StratifiedKFold(5, shuffle=True, random_state=42)`. **Fold bölümü her deneyde aynı**, bu yüzden OOF'lar doğrudan karşılaştırılabilir ve ensemble edilebilir.
- 12 epoch, batch size 32, AdamW (weight decay 0.05).
- 1 epoch warmup + cosine schedule.
- Label smoothing 0.1, drop_path 0.2 (Base modellerde 0.3), grad clip 1.0.
- En iyi epoch, val macro F1'e göre seçiliyor. Test tahminlerinde hflip TTA kullanılıyor.
- Test tahmini = 5 fold modelinin ortalaması.

---

## 3. Notebook notebook ne yaptık, ne öğrendik

### Notebook 01: exp01 baseline (ConvNeXt-S)
- **Kod mimarisi** (sonraki bütün notebook'larda aynı):
  - Notebook, `%%writefile train.py` ile bir eğitim script'i yazıp `!python train.py --folds ...` ile çalıştırıyor.
  - Görseller RAM'e önceden yükleniyor, DataLoader kullanılmıyor. Augmentation GPU'da yapılıyor: `affine_grid` ile RandomResizedCrop (alan 0.5–1), yatay flip, parlaklık/kontrast/doygunluk.
  - Hassasiyet: sm80+ GPU'larda (A100/L4) bf16, T4'te fp16 + GradScaler.
  - Her fold bitince `folds/foldK_{oof,test}.csv` ve `foldK_score.json` yazılıyor. `merge_outputs()` bunları birleştirip `submission.csv`, `oof_probs.csv`, `test_probs.csv` ve `scores.json` üretiyor. Dosyalar atomik yazılıyor, yarıda kesilen bir çalışma da kurtarılabiliyor.
- **Kaggle sürümü:** önce DataParallel kullandık, toplam 14 img/s ile çok yavaştı. Her GPU'ya ayrı süreç verip fold'ları bölünce GPU başına ~35 img/s'ye çıktı. Kaggle commit'leri kuyrukta çok bekledi, bu yüzden Colab'a geçtik.
- **Sonuç:** OOF 0.8946 (fold'lar .899/.889/.904/.895/.887), LB 0.839. Uzun süre en iyi tek model bu oldu.
- **Zayıf nokta:** gazellegrants (F1 0.786). En sık karışmalar: grants→impala 135, grants→thomsons 71.

### Notebook 02: exp02 EfficientNetV2-S 384×512
- Görselleri büyüterek (upsample) daha yüksek çözünürlükle denedik.
- OOF 0.8800, LB 0.811. exp01 ile eşit ensemble LB'de 0.830'a düştü.
- **Ders:** exp01 ile çok korele (testte %93.8 aynı tahmin). Hem zayıf hem benzer bir modeli eşit ağırlıkla eklemek zarar veriyor. Büyütülmüş çözünürlük + EffNet testte genelleşmedi.

### Notebook 03: exp03 pseudo-labeling (PRESET'li notebook)
- exp01'in testte p≥0.9 güvenle tahmin ettiği 1233 görsel, her fold'da eğitime eklendi. Validation yalnızca gerçek train görsellerinden oluşuyor.
- Ayarlar notebook'tan `CFG_JSON` ortam değişkeniyle train.py'ye geçiyor. Preset'ler: `exp03_pl`, `exp04_pl_strongaug`, `exp05_base_pl`, `exp06_pl2`.
- OOF 0.8913, LB 0.838. Kazanç yok.
- **Ders:** testte exp01'den sadece 40 tahmin değişti, hepsi pseudo-label almayan belirsiz görsellerde. Değişimlerin yarısı doğruya, yarısı yanlışa gitti. Model kendi etiketlerini onayladı, yeni bir şey öğrenmedi.

### Notebook 07: exp07 CLIP ConvNeXt-Base
- **Hipotez:** CLIP ön-eğitimi dağılım kaymasına (test farklı kameralardan geliyor) daha dayanıklıdır.
- A100 bulunamadı, L4'te koştu: ~73 s/epoch, 5 fold ~80 dk. En iyi epoch 11–12 çıktı, yani model az eğitildi.
- OOF 0.8850, LB 0.818.
- **Ders:** exp01'in emin olduğu görsellerde %99.8 aynı tahmin, belirsiz görsellerde daha kötü. Farklı ön-eğitim bile tam görsel modelin hatalarını değiştirmedi. **Ama** 4'lü ensemble'ın içinde işe yaradı (bkz. 0.854).

### Notebook 08: exp08 MegaDetector kırpma (kırılma noktası)
- **Neden bu deney (12-10 analizi):**
  - Bütün tam görsel modeller testte birbiriyle %94–98 aynı tahmin ediyor, yani aynı hataları yapıyorlar.
  - 30 OOF hatası ve 30 belirsiz test görseline elle bakıldı. Yaklaşık 1/3'ünde hayvan **çok küçük/uzak**, 1/4'ü aşırı yakın/kısmi çekim, birkaçı gece/IR, birkaçı etiket gürültüsü.
  - **Arka plan bilgi taşımıyor:** aynı kamera sahnesinden gelen train çiftlerinin (32×24 parmak izi, sim>0.99) yalnızca %56'sı aynı etiketli.
- **Akış:**
  1. MegaDetector v5a, train+test'in tamamı üzerinde çalışıyor. `megadetector` pip paketi, Colab'ın torch kurulumu bozulmasın diye ayrı bir virtualenv'e (`/content/mdenv`) kuruluyor. Çağrı: `python -m megadetector.detection.run_detector_batch MDV5A <DATA> out.json --recursive --output_relative_filenames --threshold 0.05`. Sonuç Drive'da `SENG460/megadetector/md_v5a.json`, bir kez çalışıyor.
  2. Kırpma kutusu:
     - Güveni ≥0.2 olan hayvan kutularının birleşimi alınıyor. Hiçbiri yoksa ve en iyi kutu ≥0.1 ise o tek kutu.
     - Kutuya %15 + 8 piksel pay ekleniyor, oran 4:3'e getiriliyor.
     - Genişlik en az 0.3W, yani en fazla 3.3× zoom.
     - Kutu görselin %70'inden büyükse kırpma yapılmıyor, tam görsel kullanılıyor.
     - Sonuç `SENG460/megadetector/crops.csv` dosyasına yazılıyor (sütunlar: `id, split, has_crop, x0, y0, x1, y1` normalize, `md_conf, n_det, zoom`).
  3. train.py'de `CFG['crop_csv']` dolu ise her görsel kutuya göre kırpılıp 288×384'e büyütülüyor (BICUBIC), sonra RAM'e yükleniyor. Rastgele kırpma daha yumuşak: `crop_scale_min=0.6`.
  4. Son hücre: exp01 ile ağırlık ızgarası (w=0..1), "kapı" kuralı (sadece kırpılan görsellerde birleştir), zoom kovalarına göre doğruluk, test uyumu. Yazılan dosyalar: `submission.csv`, `submission_ens050.csv`, `submission_ens_best.csv`.
- **Sonuçlar (A100, epoch 15 s, eğitim ~20 dk):**
  - Train'in %39'u (2342), testin %38'i (680) kırpıldı.
  - OOF 0.8963, exp01'i tek başına geçen ilk model. Fold'lar .906/.893/.901/.889/.893.
  - exp01 ile anlaşamadığı 381 OOF görselinde exp01 159, exp08 165 doğru: farklı ama eşit güçte bir görüş.
  - exp01+exp08 eşit: OOF 0.9010, **5 fold'un 5'inde de** exp01'den iyi, bootstrap'ta exp01'i geçme oranı %99.4.
  - LB: exp08 tek başına **0.829** (exp01'in altında), exp01+exp08 **0.847**.
- **Ders:** kırpma modelinin değeri tek başına gücünde değil, exp01'in hatalarını tamamlamasında.

### Yerelde üretilen 4'lü ensemble: 0.854 (en iyi)
- exp01 + exp03 + exp07 + exp08 `test_probs.csv` dosyalarının eşit ağırlıklı ortalamasının argmax'ı. OOF 0.9024.
- 0.847'lik dosyadan yalnızca **26 test görselinde** farklı, ama LB +0.007 arttı.
- **Ders:** tek başına zayıf modeller (exp07 LB 0.818, exp03) kırpma görüşüyle birlikte çeşitlilik katıyor. 26 görsel küçük bir örnek, bir kısmı şans olabilir. Ama yön açık: **farklı görüşler + çok sayıda model**.
- Yeniden üretmek için (`id` sırası sample_submission ile aynı olmalı):
  ```python
  C = ['empty','gazellegrants','gazellethomsons','hartebeest','impala','wildebeest']
  ss = pd.read_csv('sample_submission.csv')
  T = sum(pd.read_csv(f'{e}/test_probs.csv').set_index('id').loc[ss.id][C].values
          for e in ['exp01','exp03','exp07','exp08_md_crop'])
  pd.DataFrame({'id': ss.id, 'label': np.array(C)[T.argmax(1)]}).to_csv('sub.csv', index=False)
  ```

### Notebook 09: exp09 Base + kırpma (hazır, çalıştırılmadı)
- Notebook 08 ile aynı kod. PRESET `exp09_md_crop_base`: `convnext_base.fb_in22k_ft_in1k_384`, drop_path 0.3, lr 1e-4. timm model adı başta kontrol ediliyor.
- MegaDetector tekrar çalışmıyor, Drive'daki `md_v5a.json` dosyasından aynı `crops.csv` yeniden üretiliyor.
- Son hücre ek olarak **dengeli** ensemble üretiyor: 0.5×exp01 + 0.25×exp08 + 0.25×exp09. Dosyası `submission_ens_01_08_exp09_dengeli.csv`. Fold fold karşılaştırma yapıyor ve 0.847'lik dosyadan kaç görselde farklı olduğunu yazıyor.
- **Not:** 5. bir ImageNet ConvNeXt eklemek yerine mimari + biyolojik ön-eğitim sıçraması için Notebook 10 (`exp10`) önceliklendirildi.

### Notebook 10: exp10 EVA-02 Large iNat21 + 2 Aşamalı Fine-Tuning (LP-FT + LLRD) + MegaDetector Dual-View (2. BÜYÜK KIRILMA: LB 0.854 → 0.882)
- **Ne düşündük / Hipotez (12-11 gece analizi):**
  - Mevcut 5 modelin hiçbirinin bilemediği 326 OOF görselin **163'ü (%50) `gazellegrants`**, toplam **247'si (%76)** ince ceylan/antilop ayrımıydı (`grants ↔ impala` ve `grants ↔ thomsons`). ImageNet-1k ön-eğitiminde ceylan türleri tek `"gazelle"` sınıfında toplandığı için genel amaçlı omurgalar boynuz/kürk/şerit gibi ince Bovidae ayrımlarında zorlanıyordu. *(Sunum için bilimsel doğruluk notu: `iNat21` 10.000 sınıf listesinde `impala`, `hartebeest`, `wildebeest` ve `Gazella gazella` doğrudan yer alırken `Nanger granti` ve `Eudorcas thomsonii` ayrı sınıf etiketi olarak yoktur; kazanç "model bu iki etiketi ezbere biliyordu"dan değil, CLIP-2B + 10.000 türlük ince-taneli biyolojik özellik temsillerinden gelmektedir.)*
  - `0.854` ensemble'ındaki 4 modelin tamamı `ConvNeXt` (CNN) ve 3'ü tam görsel (%75 oy) olduğu için `exp08`'in doğru bildiği 85 OOF görseli oy çokluğuyla kaybediliyordu.
  - Ayrıca önceki deneylerde tüm katmanlara ve rastgele başlayan `head`'e tek tip `lr=1e-4` verilmesi ön-eğitim özelliklerini aşındırıyor (`exp07` CLIP LB 0.818) ve görsellerin altındaki ~14px kamera/tarih şeridi (`Covert / ScoutGuard`) train-kamera ezberini tetikliyordu.
- **Neler değişti / Ne yaptık (`_generators/make_colab_nb10.py` → `10_eva02_inat21_md_colab.ipynb`):**
  *(Not: Aşağıdaki bileşenler tek seferde birlikte devreye alındı; süre/hak kısıtı nedeniyle tek tek ablasyonla ayrıştırılmadı.)*
  1. **Uzman Biyolojik Ön-Eğitim + Yeni Mimari (ViT, Native Ölçek):** `eva02_large_patch14_clip_336.merged2b_ft_inat21` (CLIP Merged-2B → **iNaturalist-2021 10.000 canlı türü, 2.7M görsel**, 2D RoPE + SwiGLU), `dynamic_img_size=True` ile **native `288×384` ölçeğine birebir uyan `294×392`** (`21×28` patch = tam 3:4 oran, 588 token — yapay büyütme yok!).
  2. **2 Aşamalı OOD-Güvenli Fine-Tuning (LP-FT + LLRD):**
     - *Aşama 1 (Epoch 1 — Linear Probe):* 304M parametrelik omurga donuk, sadece yeni 6 sınıflı başlık (`lr=1e-3`) ısıtılır → iNat21 özellikleri ilk gradyan şokuyla bozulmaz.
     - *Aşama 2 (Epoch 2–10 — LLRD):* Üst bloklardan alt bloklara azalan LR (`head: 1.5e-4`, `üst blok ~3.7e-5 → alt blok ~5e-6`, `llrd=0.92`, 1D norm/bias/pos_embed `wd=0.0`), `batch_size=16, grad_accum=2` (efektif 32).
  3. **Akıllı Kırpma (`crops_v2.csv`) + Alt Şerit Temizliği + Dual-View:** Drive'daki `md_v5a.json` yeniden kullanıldı. Çoklu kutu birleşimi >%72 olup iptal edilen görsellerde en yüksek güvenli ana hayvana geri düşüldü (`fallback`) ve `min_w_frac=0.25` (4.0× zoom) ile kırpma oranı `%39 → %56.6`'ya (`3396/6000` train, `1009/1800` test) çıktı. Tam görsellerdeki alt 14px kamera/tarih şeridi kırpıldı. Eğitimde `p_crop_train=0.80`; tahmin anında hem kırpma TTA hem tam görsel TTA birleştirildi (`Dual-View = 0.75×Crop + 0.25×Full`).
- **Ölçülen Sonuçlar (Colab A100-80GB, bf16, ~16.5 dk/fold, 5 fold ~82 dk):**
  - **Tekil OOF Macro F1:** **`0.9139`** (`crop: 0.9128`, `full: 0.9051`) — Fold'lar: `.9197 / .9108 / .9199 / .9123 / .9063` (best ep: 10, 6, 7, 7, 9). Tek başına eski 4'lü ensemble'ı (`0.9024`) **5/5 fold'da `+0.0115`** geçti!
  - **Sınıf bazlı sıçrama (`ens4 0.854` → `exp10`):** `gazellegrants` **`0.7962 → 0.8168 (+0.0205)`**, `hartebeest` **`0.9319 → 0.9464 (+0.0146)`**, `impala` `0.8858 → 0.8961 (+0.0103)`, `gazellethomsons` `0.9067 → 0.9168 (+0.0100)`, `wildebeest` `0.9655 → 0.9725 (+0.0071)`, `empty` `0.9284 → 0.9347 (+0.0064)`. LogLoss `0.3368 → 0.3235`.
  - **Test sınıf dengesi:** Eski modellerde düşük kalan `impala` `275 → 286`'ya, fazla tahmin edilen `gazellegrants` `313 → 305`'e dengelendi; `0.854`'ten `93` test görselinde ayrıştı.
  - **Public LB Sonuçları:**
    - `exp10` tek başına (`submission_exp10_eva02_inat21_md_single.csv`): **`0.881`** (+0.027 tek model sıçraması!).
    - `geom75` (`0.75×log(exp10) + 0.25×log(ens4)`, OOF `0.9164`, **5/5 fold** vs `0.854` & `exp10`): **`0.882` (EN İYİ LB, 1. sıraya 0.002 kaldı)**.
    - `w60` (`0.60×exp10 + 0.40×ens4`, OOF `0.9164`, 4/5 fold): `0.881`.
- **Çıkarılan Dersler (Sunum İçin Ana Bulgular):**
  1. **CV–LB OOD makası dramatik biçimde daraldı:** Eski modellerde `-0.055` olan fark `exp10`'da **`-0.033`**'e indi (`0.9139 → 0.881`). Biyolojik tür ön-eğitimi + native `294×392` çözünürlük + LP-FT/LLRD + alt kamera bandı temizliği, testteki yabancı kameralara gerçek genelleme sağladı.
  2. **Çok güçlü model ile zayıf modelleri birleştirirken ağırlık kritik:** `ens5_equal` (`%20 exp10`) OOF'u `0.9087`'ye düşürdü (eski 4 model `%80` oyla `exp10`'u ezdi). `0.881` ile `0.854` birleşiminde optimum nokta `%75 exp10` (`geom75` → `0.882`) oldu.

### Notebook 11: `exp11` (ConvNeXt-Large iNat21 @ 336×448) ve `exp12` (ViT-Large DataComp-XL iNat21 @ 336×448) + CV–LB Ayrışması Adli Analizi (12-13 Gece)
- **Ne amaçladık / Mühendislik iyileştirmeleri (`_generators/make_colab_nb11.py` → `11_convnext_l_inat21_colab.ipynb`):**
  - `exp10`'un yanına kendi denginde, farklı mimari ve ön-eğitim havuzlarından gelen 2. ve 3. `iNat21` uzmanlarını (`LAION-2B → iNat21 ConvNeXt-L` ve `DataComp-XL → iNat21 ViT-L`) eklemek ve modellerin iNat21 ön-eğitim ölçeğine (`384–448px`) uyum için `336×448` (3:4) çözünürlükte koşmak.
  - Claude + Gemini ortak kod incelemesiyle (`CLAUDE_ANALIZ.md` §4, §8, §9) önemli altyapı iyileştirmeleri yapıldı:
    1. `ConvNeXt-Large-MLP` içindeki `NormMlpClassifierHead` yapısında ön-eğitimli `head.pre_logits.fc` (`1536×1536`, 2.36M param) LP aşamasında korundu; sadece `model.get_classifier()` (`head.fc`, 9.222 param) `lr=1e-3` ile ısıtıldı.
    2. `DEBUG=True` ayrı `_debug` klasörüne ve yalnızca Fold 0 olarak izole edildi; `resume` kontrolüne satır sayısı ve `cfg_sig` doğrulaması eklendi.
    3. Eğitim `subprocess.Popen(..., start_new_session=True)` ile arka plana alındı; kısmi fold (Bug #8 `inner join`) korumalı ensemble değerlendirme hücresi ve CSV sonrası güvenli `fp16 .pth` ağırlık kaydı eklendi.
- **Deney 1 — `exp11_convnext_l_inat21_md` Sonuçları (A100-80GB, `channels_last` bf16, LP 23–33s / FT 44s, ~7.9 dk/fold, 5 fold ~39 dk):**
  - **Tekil OOF Macro F1:** **`0.9058`** (`crop: 0.9026`, `full: 0.8983`, LogLoss `0.3388`) — Fold'lar: `.9124 / .9039 / .9061 / .9070 / .8995` (best ep: 10, 7, 9, 10, 8). Sınıf F1'leri: `empty: 0.9402, gazellegrants: 0.7892, gazellethomsons: 0.9153, hartebeest: 0.9416, impala: 0.8758, wildebeest: 0.9726`.
  - `exp10` ile OOF hata korelasyonu: Pearson **`r = 0.710`** (test farkı: 76 görsel).
  - **Ensemble OOF:** `geo_pair(60/40) + %15 ens4` (`exp11/submission_ens_10_new_ens4_15.csv`) → **OOF `0.9186`**, LogLoss `0.3015` (vs `exp10`: 5/5 fold, vs `geom75`: 4/5 fold, `geom75`'ten sadece **26** test görselinde farklı).
  - **Public LB:**
    - `exp11/submission_ens_10_new_ens4_15.csv` (OOF `0.9186`): **`0.871`** (`-0.011` vs `0.882`).
    - Tanı amaçlı `exp11` tekil (`exp11/submission_exp11_convnext_l_inat21_md_single.csv`, OOF `0.9058`): **`0.809`** (`-0.073` vs `0.882`!).
- **Deney 2 — `exp12_vit_l_datacompxl_inat21_md` Sonuçları (A100-80GB, bf16, LP 26s / FT 69s, ~11.6 dk/fold, 5 fold ~58 dk):**
  - **Tekil OOF Macro F1:** **`0.9139` (`0.913937`)** (`crop: 0.9121`, `full: 0.9068`), **OOF LogLoss: `0.3207`** (`exp10`'un `0.3235`'inden bile düşük!) — Fold'lar: `.9114 / .9098 / .9203 / .9189 / .9089` (best ep: 9, 5, 6, 5, 10). Sınıf F1'leri: `empty: 0.9417, gazellegrants: 0.8112, gazellethomsons: 0.9207, hartebeest: 0.9456, impala: 0.8938, wildebeest: 0.9706`.
  - `exp10` ile OOF hata korelasyonu: **`r = 0.697`** (test farkı: 58 görsel); `exp11` ile `r = 0.675`.
  - **Ensemble OOF Rekorları:**
    - `geo_50_50` (`0.50×log(exp10) + 0.50×log(exp12)`, `exp12/submission_ens_10_new_geo50.csv`): **OOF `0.9194`** (`+0.0030` vs `geom75`), LogLoss `0.3008`, **`exp10` ve `geom75`'e karşı 5/5 fold kazanç**, `geom75`'ten yalnızca **24 / 1800** test görselinde farklı!
    - `geo_pair(50/50) + %15 ens4` (`exp12/submission_ens_10_new_ens4_15.csv`): **OOF `0.9195`**, **LogLoss `0.2959`** (5/5 fold, `geom75`'ten sadece **18** test görselinde farklı — projenin en yüksek CV skoru).
    - `TRIAD_inat21` (`exp10 + exp11 + exp12` eşit geo): **OOF `0.9189`**, LogLoss `0.2976` (5/5 fold).
  - **Public LB:** `exp12/submission_ens_10_new_geo50.csv` (OOF `0.9194`, 5/5 fold) yüklendi → **`0.858`** (`-0.024` vs `0.882`!).
- **Neden OOF `0.9194` (ve Sadece 24 Değişen Satır!) Public LB'de `0.858` Verdi? — İki Kritik Adli Bulgu:**
  1. **Matematiksel Kanıt: Public LB, 1800 Test Görselinin Küçük ve/veya Kamera-Dengesiz Bir Alt Kümesidir!**
     - MD5, satır sayısı (`1800`) ve ID sırası kontrolleriyle yüklenen tüm CSV'lerin %100 hatasız olduğu doğrulandı (`(1)` kopyaları da byte-byte aynı).
     - `exp12/submission_ens_10_new_geo50.csv` (`0.858`), `geom75` (`0.882`) ile **1800 satırın 1776'sında (%98.67) birebir aynıdır**; yalnızca **24** sınırda görselde ayrışır (bu 24 görselde `exp10` ortalama güveni `0.519` — tam yazı-tura, ve 24 satırın 10'unda `exp12_geo50` zaten `0.881` alan tekil `exp10` ile aynı etiketi vermektedir; üç `0.881/0.882` dosyasının üçünden birden ayrıştığı satır sayısı **yalnızca 10 / 1800**'dür!).
     - **Monte-Carlo Üst Sınır Teoremi:** Eğer Public LB 1800 dengeli test görselinin tamamı üzerinden hesaplansaydı, **24 satırın 24'ü de %100 doğrudan %100 yanlışa dönse bile** Macro F1 matematiksel olarak **en fazla `0.0135` düşebilir** (taban `0.8685`, asla `0.858` olamaz!). Aynı şekilde `exp11` tekilin (`70` fark) 1800 dengeli görseldeki matematiksel maksimum düşüşü **`0.0393`**'tür (taban `0.8427`, asla `0.809` olamaz!).
     - Gözlenen `-0.024` ve `-0.073` düşüşlerinin teorik tam-test tavanının **~1.8 katı** olması, Kaggle Public LB'nin **1800 test görselinin küçük bir dilimi (ör. %15–30 = 270–540 görsel) ve/veya kamera bazlı bölündüğü için `gazellegrants` gibi bir sınıfta az örnek içeren bir kesit** olduğunu matematiksel kesinlikle kanıtlar (nitekim `e12`'nin 24 farkının **19'u**, `s11`'in 70 farkının **46'sı** `gazellegrants` sınıfına dokunmaktadır; küçük bir Public LB diliminde az örnekli bir sınıfta 4–5 net kayıp tek başına Macro F1'i `-0.024` oynatır!). **Sonuç: Test setinin kalan %70–85'lik büyük çoğunluğu Private LB'dedir!**
  2. **Teknik Kök Neden: `336×448` Yapay Büyütme (Upsampling), Kırpılmış Hayvanlarda (`has_crop=1`) 6/6 Sınıfta Geri Tepti!**
     - Proje boyunca **native `~288×384` ölçeğinde** eğitilen her model (`exp01 @ 288×384 → 0.839`, `exp03 @ 288×384 → 0.838`, **`exp10 @ 294×392 → 0.881`**) Public LB'ye sağlam genelleşirken; **yapay büyütülmüş (upsampled)** çözünürlükle eğitilen her model (`exp02 @ 384×512 → 0.811`, `exp08` %100 büyütülmüş kırpma `→ 0.829`, **`exp11 @ 336×448 → 0.809`**, **`exp12 @ 336×448` karışımı `→ 0.858`**) Public LB'de sert düştü!
     - **OOF Dilim Otopsisi (`has_crop=1` vs `has_crop=0`):** `exp12` genel OOF'ta `exp10` ile eşit (`0.9139` vs `0.9139`) göründü; ancak OOF ikiye ayrıldığında çarpıcı gerçek ortaya çıktı:
       - **`has_crop=1` (hayvan tespit edilip kırpılan 3396 OOF görseli — `4.0×` zoom üstüne `336×448`'e `4.67×` bicubic büyütme yapılan asıl hayvan dilimi):** `exp10` (`294×392`) Macro F1'de **`0.9112`** alırken `exp11` **`0.8947` (-0.0165)** ve `exp12` **`0.8965` (-0.0147)** aldı! Üstelik `exp10`, `has_crop=1` diliminde **6 sınıfın 6'sında da hem `exp11`'i hem `exp12`'yi geçti** (`grants: 0.8278 vs 0.8000/0.8221`, `thomsons: 0.9534 vs 0.9465/0.9529`, `hartebeest: 0.9565 vs 0.9509/0.9456`, `impala: 0.9035 vs 0.8898/0.8985`, `wildebeest: 0.9861 vs 0.9813/0.9797`)!
       - `exp12` genel OOF eşitliğini yalnızca **`has_crop=0` (kırpılmayan / çoğunluğu `empty` olan 2604 görsel: `0.8851 vs 0.8782`, `empty F1 0.9417 vs 0.9347`)** diliminden kazandı; fakat testte `geom75` ile ayrıştığı 24 görselin **%67'si (`16/24`) `has_crop=1`** ve **%79'u (`19/24`) `gazellegrants`** olduğu için zayıf olduğu dilimde `exp10`'un doğru tahminlerini bozdu!
       - Buna ek olarak `StratifiedKFold` içinde train ve val aynı kameraları paylaştığı için bicubic büyütmenin büyüttüğü JPEG blok/sensör dokuları OOF'ta cezalandırılmıyor, fakat yabancı test kameralarında (`Adversarial AUC = 0.815`) OOD hatasına dönüşüyor.

### Notebook 12: `exp13` EVA-02 Large @ Native `294×392` + Kamera-Kümeli `StratifiedGroupKFold(5)` + Checkpoint Soup (YENİ REKOR: LB **0.883**, OOF **0.9202**)
- **Ne yaptık (`_generators/make_colab_nb12.py` → `12_eva02_camgkf_soup_colab.ipynb`):**
  1. Testte `0.881` kanıtlanmış `EVA-02 Large iNat21 @ native 294×392` omurgası korundu (`336×448` büyütme tamamen terk edildi).
  2. `StratifiedKFold` yerine `32×24` sahne parmak iziyle **Kamera-Kümeli `StratifiedGroupKFold(5, seed=2026)`** (`4054` sahne kümesi, çapraz-fold `sim>=0.97` oranı `%25.6 → %11.3`, test setinin `%8–11` oranıyla birebir uyumlu!) kuruldu.
  3. Her fold'un en iyi 2 FT epoch ağırlığı (`0.60/0.40`) **Checkpoint Soup (SWA)** ile birleştirildi; 9 epoch (`1 LP + 8 FT`, `p_crop_train=0.72`, `dual_crop_w=0.72`) A100-40GB'de ~80 dk sürdü ve `02:26`'da tamamlandı.
- **Sonuçlar & 3'te 3 Birebir Sıralama Doğrulaması (`02:29` yüklemeleri):**
  - `exp13` tek başına daha zor kamera-gruplu doğrulamada bile `exp10`'u geçti: **OOF `0.9143`** (`exp10: 0.9139`), **Yabancı Kamera (`<0.90`): `0.9076`** (`exp10: 0.9042`, `+0.0034`!), **LogLoss `0.3184`** (`exp10: 0.3235`).
  - Yüklenen 3 dosya hem OOF, hem Yabancı Kamera, hem LogLoss, hem Public LB'de **birebir aynı sırada** dizildi:
    1. `SUB_14DEC_NB12_2_PURE_eva10x.csv` (`exp10+exp13` saf 10-model EVA-02): OOF `0.9175`, Yabancı `0.9084`, LL `0.3049` → **LB `0.880`**
    2. `SUB_14DEC_NB12_3_CONS_eva10x_g75style.csv` (`+ %25 ens4`, %100 native): OOF `0.9195`, Yabancı `0.9085`, LL `0.2957` → **LB `0.882`** *(Final Seçim 2)*
    3. **`SUB_14DEC_NB12_4_HYBRID_eva10x_12full12_ens4.csv`** (`+ %12 exp12_full`, sıfır `336×448` kırpma): **OOF `0.9202`, Yabancı `0.9108`, LL `0.2932`, 5/5 fold** → **LB `0.883` (YENİ EN İYİ, 1. sıraya 0.001!)** *(Final Seçim 1)*
- **Yarınki Son 3 Hak İçin Altın İpucu:** Sadece `%12` büyütülmemiş `exp12_full` bile skoru `0.882 → 0.883` yaptı. Yani `ViT-Large DataComp-XL` gerçek çeşitlilik katıyor! Yarın `Notebook 12` içindeki hazır **2. preset (`exp14_vitl_native294_camgkf`: native `294×392` `ViT-Large DataComp-XL` + Kamera-Kümeli `GroupKFold` + Soup, A100 ~38 dk)** eğitilerek `exp10 + exp13 + exp14 + ens4` 15-model native süper ensemble ile **`0.884+` 1.'lik** hedeflenecek!

---

## 4. Analiz bulguları (kararları yönlendiren)
1. **CV–LB farkı ~0.055–0.07**, ama tek modellerde **sıralama birebir tutuyor**: 0.8946→.839, 0.8913→.838, 0.8850→.818, 0.8800→.811. Bir istisna var: exp08 (OOF 0.8963 → LB 0.829). Kırpma modelinin OOF'u testtekinden iyimser.
2. **Test farklı kamera/sahnelerden geliyor:** adversarial validation AUC 0.815. Testin train'de yakın sahnesi daha az.
3. **Seri sızıntısı yok.** Aynı kamera farklı türlerle tekrar ediyor, arka plan etiketi söylemiyor. Testte sahne gruplarına göre tahmin yumuşatmak işe yaramaz.
4. **Belirsiz 567 test görseli** (exp01 p<0.9) asıl savaş alanı, bu dilimde tahmini doğruluk ~%60. Güvenli 1233 görselde bütün modeller aynı tahmini yapıyor.
5. Elenen yöntemler: sınıf ağırlığı/eşik ayarı (0.8946→0.8937), dengeli atama (→0.8903), pseudo-label (LB 0.838), eşit ağırlıklı zayıf+güçlü ensemble (`exp01+exp02` 0.839→0.830; `ens5_equal` 0.9139→0.9087).
6. Etiket gürültüsü var: impala gibi görünen görseller "grants" olarak etiketlenmiş. Düzeltmeye uğraşmamak gerek.
7. **Alan-özel ön-eğitim + OOD-güvenli fine-tuning (LP-FT + LLRD) + alt şerit temizliği + native çözünürlük (`294×392`):** ImageNet modelleriyle `-0.055` olan CV–LB makasını **`-0.033`'e** indirdi (`exp10` OOF `0.9139` → LB `0.881`).
8. **Tek görüş vs Dual-View:** Sadece kırpma (`exp08`) tek başına LB'de düşerken, aynı modelde kırpma + tam görsel birleştirmek (`exp10` Dual-View) hem OOF'ta (`0.9051` full / `0.9128` crop → `0.9139` dual) hem tekil LB'de (`0.881`) açık ara kazandı.
9. **Yapay çözünürlük büyütme (Upsampling `336×448` / `384×512`) tuzağı:** Kaynak görseller `384×288` iken (özellikle `4.0×` kırpma sonrası ~`96×72` piksellik hayvan kutusunu `448×336`'ya `4.67×` bicubic büyütmek) `has_crop=1` diliminde 6 sınıfın 6'sında da OOF'u düşürdü (`exp10: 0.9112` vs `exp11: 0.8947`, `exp12: 0.8965`) ve yabancı test kameralarında (`exp02 → 0.811`, `exp11 → 0.809`, `exp12 geo50 → 0.858`) sert Public LB kaybı yarattı.
10. **Public LB alt-küme / varyans gerçeği (Matematiksel kanıt):** `0.882`'den yalnızca 24 satırda (%1.33) ayrışan `exp12 geo50`'nin `-0.024` (`0.858`) düşmesi (1800 dengeli görselde teorik maksimum düşüş `0.0135`), Public LB'nin 1800 test görselinin küçük ve/veya sınıf/kamera dengesiz bir kesiti olduğunu, dolayısıyla final değerlendirmede (Private LB, %70–85 çoğunluk) **en yüksek Public LB (`0.882`) ile en yüksek 5-fold CV ensemble'ını (`0.9195`) birlikte seçerek (2 final submission hedge) risk dağıtmanın zorunlu olduğunu** kanıtladı.

---

## 5. Dosya ve klasör haritası
**Yerel** (`C:\Users\yusev\OneDrive\Desktop\SENG460\`):
- `train.csv`, `sample_submission.csv`, `seng-460/{train,test}/{train,test}`. Kullanılanlar `train/train` ve `test/test`, diğer kopyalar aynı dosyalar.
- `exp01/`, `exp02/`, `exp03/`, `exp07/`, `exp08_md_crop/`, `exp10_eva02_inat21_md/`, `exp11/`, `exp12/`: her birinde `oof_probs.csv` (sütunlar `id,label,fold,<6 sınıf>`), `test_probs.csv` (`<6 sınıf>,id`), `scores.json`.
  - `exp03/`: `submission (2).csv` (exp03 tek, LB 0.838) ve `submission_ensemble_exp01.csv`.
  - `exp07/`: `submission (3).csv` (exp07 tek, LB 0.818) ve `submission_ensemble_exp01.csv`.
  - `exp08_md_crop/`: `submission.csv` (0.829), `submission_ens050.csv` (0.847), `submission_ens_best.csv` (yüklenmedi), `submission_ens_01_03_07_08.csv` (0.854), `folds/`.
  - `exp10_eva02_inat21_md/`: `oof_probs{,_crop,_full}.csv`, `test_probs{,_crop,_full}.csv`, `scores.json`, `folds/`, `submission_exp10_eva02_inat21_md_single.csv` (**0.881**), `submission_ens_w60_exp10_ens4.csv` (0.881), **`submission_ens_geom75_exp10_ens4.csv` (0.882 – EN İYİ PUBLIC LB)**.
  - `exp11/`: `oof_probs{,_crop,_full}.csv`, `test_probs{,_crop,_full}.csv`, `scores.json`, `folds/`, `submission_exp11_convnext_l_inat21_md_single.csv` (LB **0.809**), `submission_ens_10_new_ens4_15.csv` (OOF 0.9186, LB **0.871**), `submission_ens_10_new_geo{50,60,70}.csv`. *(Drive'da ayrıca 5 fold `*_fp16.pth` ağırlıkları mevcut, fold başı 379 MB).*
  - `exp12/`: `oof_probs{,_crop,_full}.csv`, `test_probs{,_crop,_full}.csv`, `scores.json`, `folds/`, `submission_exp12_vit_l_datacompxl_inat21_md_single.csv` (OOF 0.9139, yüklenmedi), `submission_ens_10_new_geo50.csv` (OOF 0.9194, LB **0.858**), **`submission_ens_10_new_ens4_15.csv` (OOF 0.9195, LL 0.2959 – EN İYİ 5-FOLD CV)**, `submission_ens_triad_inat21.csv` (OOF 0.9189). *(Drive'da ayrıca 5 fold `*_fp16.pth` ağırlıkları mevcut, fold başı 579 MB).*
- Kökteki `submission.csv` = exp01 (0.839).
- `notebooks/` + `notebooks/_generators/`: notebook'lar elle düzenlenmiyor, generator'larla üretiliyor:
  - `make_colab_nb03.py <train_colab_base.py> <out> 03|07`
  - `make_colab_nb08.py <train_colab_base.py> <out> exp08_md_crop|exp09_md_crop_base`
  - `make_colab_nb10.py <train_colab_base.py> <out> [exp10_eva02_inat21_md|exp10b_eva02_base_md|exp11_convnext_l_inat21_md]`
  - `make_colab_nb11.py <train_colab_base.py> <out> [exp11_convnext_l_inat21_md|exp12_vit_l_datacompxl_inat21_md]`
  - `train_colab_base.py`: exp01'in train.py kaynağı. Generator'lar bu dosyayı `patch()` ile değiştiriyor; patch edilecek metin dosyada birebir ve tek sefer geçmeli.

**Drive** (`MyDrive/SENG460/`): `exp01_convnext_small/`, `exp03_convnext_s_pl/`, `exp07_convnext_b_clip/`, `exp08_md_crop/`, `exp10_eva02_inat21_md/`, `exp11_convnext_l_inat21_md/` (+ fp16 `.pth`), `exp12_vit_l_datacompxl_inat21_md/` (+ fp16 `.pth`), `megadetector/{md_v5a.json, crops.csv, crops_v2.csv}`.
Notebook'lar exp01'i `exp01_convnext_small/` klasöründen okuyor.

**Ölçülmüş hızlar:**

| GPU | Model | Epoch süresi | 5 fold toplam |
|---|---|---|---|
| A100 | ConvNeXt-S (288×384) | ~15–16 s | ~20 dk |
| A100-80GB | ConvNeXt-Large-MLP iNat21 (336×448, `channels_last` bf16) | LP 23–33 s / FT 44 s (125 img/s) | **~39 dk** (~7.9 dk/fold) |
| A100-80GB | ViT-Large/14 DataComp-XL iNat21 (336×448, bf16) | LP 26 s / FT 69 s (77 img/s) | **~58 dk** (~11.6 dk/fold) |
| A100-80GB | EVA-02 Large iNat21 (294×392, RoPE+SwiGLU bf16) | LP 43 s / FT 99 s (55 img/s) | **~82 dk** (~16.5 dk/fold) |
| L4 | ConvNeXt-B (288×384) | ~73 s | ~80 dk |
| T4 (tek) | ConvNeXt-S | ~50 img/s | – |

Yerel RTX 2060 ölçülmedi (T4 benzeri bekleniyor). Yerelde torch kurulu değil; tüm CSV/OOF/olasılık analizleri yerelde `numpy/pandas/sklearn` ile saniyeler içinde çalışıyor.

---

## 6. Son Gün Stratejisi: Kalan Son 3 Submission ve Final 2 Seçim (Public vs Private LB Sigortası)

### 6.1. Mevcut Tablonun Özeti (Neredeyiz?)
- **Public LB En İyi:** **`0.882`** — `exp10_eva02_inat21_md/submission_ens_geom75_exp10_ens4.csv` (OOF `0.9164`; 1. sıra `0.884`).
- **5-Fold CV En İyi:** **`0.9195` (LogLoss `0.2959`)** — `exp12/submission_ens_10_new_ens4_15.csv` (`exp10 + exp12` saf `geo50` OOF `0.9194`, 5/5 fold, ama küçük Public LB diliminde `0.858`).
- **Kalan Hak:** Yarışma bitimine kadar **son 3 submission** kaldı.

### 6.2. Yarın İlk Yapılacak Analiz ve Kalan Son 3 Hak İçin 3 Seçenek
1. **Yerel Kamera-Kümeli Doğrulama (`Camera-Group OOF`, 0 Eğitim Maliyeti):**
   - `StratifiedKFold` aynı kameradan gelen kareleri hem train hem val'e koyduğu için `336×448` büyütme hatasını gizledi. Yerelde 6000 train görselinin `32×24` sahne parmak izi kümeleri üzerinde mevcut 7 modelin (`exp01, 03, 07, 08, 10, 11, 12`) **"yabancı kamera dilimi" (train'de yakın komşusu olmayan `sim < 0.90` görseller)** performansı ölçülecek.
2. **Seçenek A — Görüş-Kapılı (Gated) Hibrit Ensemble (Sıfır Eğitim):**
   - OOF otopsisinde kanıtlandığı üzere `exp12` (`336×448`) kırpılmayan tam görsellerde (`has_crop=0`, `0.8851 > 0.8782`, özellikle `empty` ve genel sahne) güçlüyken, kırpılıp `4.67×` büyütülen hayvanlarda (`has_crop=1`) `exp10`'un gerisinde kalıyor (`0.8965 < 0.9112`).
   - `has_crop=1` görsellerde `exp10` (`+ ens4`) baskın tutulup `exp12`'nin yalnızca **büyütülmemiş tam görsel (`test_probs_full.csv`)** veya `has_crop=0` katkısını alan kapılı birleşim yerelde test edilebilir.
3. **Seçenek B — Native Çözünürlükte (`288×384` veya `294×392`) Hızlı A100 Eğitimi (~25–45 dk):**
   - Büyütme (`336×448`) darboğazını tamamen ortadan kaldırmak için A100 üzerinde:
     - `convnext_large_mlp.laion2b_ft_augreg_inat21 @ 288×384` (**native çözünürlük**, A100'de sadece **~25–28 dk!**) **VEYA**
     - `vit_large_patch14_clip_336.datacompxl_ft_augreg_inat21 @ 294×392` (`exp10` ile birebir aynı native ölçek, A100'de **~38–42 dk!**) **VEYA**
     - `eva02_large_patch14_clip_336.merged2b_ft_inat21 @ 294×392` (Kamera-gruplu `GroupKFold` / farklı seed ile OOD genellemesi maksimize edilmiş 2. EVA-02).

### 6.3. Kaggle Final 2 Dosya Seçimi Kuralı (Shake-Up Koruması — ÇOK ÖNEMLİ)
Kaggle yarışma bitiminde nihai sıralama (Private LB) için **2 final submission** seçilmesine izin verir:
1. **Final Seçim 1 (Public LB Şampiyonu):** Public LB'de en yüksek skoru alan dosya (şu an **`0.882`** — `exp10_eva02_inat21_md/submission_ens_geom75_exp10_ens4.csv`, veya kalan 3 hakta `0.882`'yi geçen yeni dosya).
2. **Final Seçim 2 (Private LB / Tam-CV Sigortası):** Public LB'nin küçük/gürültülü bir alt küme olduğu matematiksel olarak kanıtlandığı için, ikinci seçim `0.882`'nin neredeyse kopyası olan başka bir tek-model dosyası değil; **hem yabancı-kamera OOF kontrolünden geçen hem de çoklu `iNat21` omurgası içeren en sağlam CV ensemble'ı** (ör. yarınki native-çözünürlük `exp10 + native_inat21 + ens4` veya kapılı `exp10 + exp12_full + ens4` / `0.9195` adayı) olmalıdır. Böylece Private LB'deki %70–85'lik ana test setinde olası bir sıralama değişimine (shake-up) karşı çift yönlü koruma sağlanır.

- **Yarışma sonrası sunum & rapor:** Bu doküman başlangıçtan finale tüm hipotezleri, elenen yöntemleri, kırılma noktalarını (`0.839 → 0.847 → 0.854 → 0.881 → 0.882`) ve `exp11/12` CV–LB adli analizini doğrudan sınıf sunumuna aktarılacak bilimsel doğrulukta tutar.

## 7. Çalışma kuralları (kullanıcı tercihleri)
- Türkçe iletişim. Notebook'lar "Run all" ile hazır çalışmalı ve çıktılar Drive'a, her fold sonunda kaydedilmeli.
- Submission'ları kullanıcı elle yükler. Hak boşa gitmesin: yüklemeden önce OOF ve test uyumu analizine dayanan bir karar kuralı önerilir.
- GPU hızı ve süre baştan tahmin edilip dürüstçe söylenir.
- Kaggle API token'ı sohbete hiçbir zaman yazılmaz ve saklanmaz (bir kez sızdı, yenilendi).
