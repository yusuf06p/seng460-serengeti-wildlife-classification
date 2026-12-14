# SENG 460 â€“ Deney GÃ¼nlÃ¼ÄŸÃ¼ ve Ä°lerleme Raporu

**Tarih:** 14 AralÄ±k 2026  
**YarÄ±ÅŸma KapanÄ±ÅŸ:** 14 AralÄ±k 2026, 23:55 (GMT+3)  
**GÃ¼ncel En Ä°yi Skor:** **0.861 Macro F1** (Kaggle Public LB, Ä°lk 6 Â· BaÅŸlangÄ±Ã§ `0.835`'ten **+0.026** artÄ±ÅŸ)  
**Kalan GÃ¼nlÃ¼k GÃ¶nderim HakkÄ±:** **1** *(final mega-ensemble iÃ§in bekletiliyor)*  
**Maliyet:** **\$0** *(tamamÄ± yerel RTX 4060 + Kaggle Ã¼cretsiz GPU kotasÄ± + aÃ§Ä±k kaynak aÄŸÄ±rlÄ±klar)*

---

## 1. Kaggle GÃ¶nderimleri ve Skor Kronolojisi

AÅŸaÄŸÄ±daki tablo, yarÄ±ÅŸma baÅŸlangÄ±cÄ±ndan bugÃ¼ne yapÄ±lan tÃ¼m 7 gÃ¶nderimin 5-fold kamera-grubu CV (`StratifiedGroupKFold`) ve Kaggle Public LB sonuÃ§larÄ±nÄ± gÃ¶sterir:

| # | Ref | Dosya | Tarih | YaklaÅŸÄ±m | 5-Fold Grup CV | Kaggle Public | DeÄŸiÅŸim / Bulgu |
| :-: | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `59499417` | [blend_dinov2b5fold_probe_w0.7.csv](submissions/blend_dinov2b5fold_probe_w0.7.csv) | 7 Ara | Tam gÃ¶rÃ¼ntÃ¼ `DINOv2-B` 5-fold FT + probe | 0.9140 | 0.828 | Tam gÃ¶rÃ¼ntÃ¼ fine-tune eÄŸitim kameralarÄ±nÄ± ezberledi |
| 2 | `59500598` | [probe_dinov2_l+clip_l336.csv](submissions/probe_dinov2_l+clip_l336.csv) | 7 Ara | Tam gÃ¶rÃ¼ntÃ¼ `DINOv2-L + CLIP L/14-336` probe | 0.8943 | 0.835 | Eski en iyi baseline (11. sÄ±ra) |
| 3 | `59830630` | [probe_dinov2l672+max+clip.csv](submissions/probe_dinov2l672+max+clip.csv) | 14 Ara | YÃ¼ksek Ã§Ã¶zÃ¼nÃ¼rlÃ¼k tam gÃ¶rÃ¼ntÃ¼ `DINOv2-L 672+max + CLIP` | 0.9003 | 0.835 | Ã‡Ã¶zÃ¼nÃ¼rlÃ¼k artÄ±ÅŸÄ± tek baÅŸÄ±na LB'yi kÄ±pÄ±rdatmadÄ± |
| 4 | `59833665` | [probe_crop_dinov2l+bioclip2+det.csv](submissions/probe_crop_dinov2l+bioclip2+det.csv) | 14 Ara | **Ä°lk saf hayvan-kÄ±rpÄ±ÄŸÄ± probe:** `GroundingDINO` kÄ±rpÄ±k + `DINOv2-L + BioCLIP2 + det` | 0.8962 | 0.836 | Arka plan atÄ±lÄ±nca ilk +0.001 artÄ±ÅŸ |
| 5 | `59833668` | [probe_crop+full_dinov2l+bioclip2+clip+det.csv](submissions/probe_crop+full_dinov2l+bioclip2+clip+det.csv) | 14 Ara | KÄ±rpÄ±k + tam gÃ¶rÃ¼ntÃ¼ birleÅŸik probe | 0.9034 | 0.834 | **Kritik bulgu:** Tam gÃ¶rÃ¼ntÃ¼ eklemek CV'yi artÄ±rsa da yeni kameralarda LB'yi dÃ¼ÅŸÃ¼rdÃ¼! |
| 6 | `59836987` | [probe_crop5_lr_mlp.csv](submissions/probe_crop5_lr_mlp.csv) | 14 Ara | **5-model saf kÄ±rpÄ±k LR + MLP** (`DINOv2-L, SigLIP2, EVA02-L, ConvNeXt-L, BioCLIP2 + det`) | 0.9037 | **0.844** | **+0.009 sÄ±Ã§rama** (~8. sÄ±ra), 0.835 tavanÄ± kÄ±rÄ±ldÄ± |
| 7 | `59845055` | [ensemble_purecrop_wavg_v1.csv](submissions/ensemble_purecrop_wavg_v1.csv) | 14 Ara | **9 dev saf-kÄ±rpÄ±k model + 5-fold `ConvNeXt-Large` kÄ±rpÄ±k fine-tune** | **0.9112** | **0.861** | **+0.017 dev sÄ±Ã§rama** (Ä°lk 6, 4. sÄ±ranÄ±n 0.001 gerisi) |

---

## 2. Ana KÄ±rÄ±lma NoktasÄ±: 2 AÅŸamalÄ± Saf Hayvan KÄ±rpma Stratejisi

### Neden `0.835` TavanÄ± KÄ±rÄ±ldÄ±?
1. **Tam gÃ¶rÃ¼ntÃ¼ modellerinin sorunu:** Test fotoÄŸraflarÄ± eÄŸitimde hiÃ§ gÃ¶rÃ¼lmemiÅŸ kameralardan geliyor ve hayvanlar karelerin yarÄ±sÄ±nda gÃ¶rÃ¼ntÃ¼nÃ¼n **%7.5'inden kÃ¼Ã§Ã¼k** bir alan kaplÄ±yor. Tam gÃ¶rÃ¼ntÃ¼ Ã¶zellikleri arka plan ipuÃ§larÄ±nÄ± taÅŸÄ±dÄ±ÄŸÄ± iÃ§in yeni kameralarda hata yapÄ±yor (`crop+full` `0.834` < `saf crop` `0.836`).
2. **Genel amaÃ§lÄ±, kurala %100 uygun hayvan dedektÃ¶rÃ¼ (`GroundingDINO-base`):**
   - Hoca MegaDetector konusunda dÃ¶nÃ¼ÅŸ yapmadÄ±ÄŸÄ± iÃ§in **MegaDetector kullanÄ±lmadÄ±** (Snapshot Serengeti verisi iÃ§erdiÄŸi iÃ§in riskli).
   - Yerine Objects365/GoldG/Cap4M ile eÄŸitilmiÅŸ aÃ§Ä±k kaynak **`IDEA-Research/grounding-dino-base`** ([detect_animals.py](src/detect_animals.py)) kullanÄ±ldÄ± (alt 18 px tarih ÅŸeridi kesilerek).
   - **DoÄŸrulama sonucu (6.000 train):** **Empty vs. Animal ROC-AUC = `0.98856`** (`thr=0.25` eÅŸiÄŸinde %95.32 hayvan yakalama, sadece %2.00 boÅŸ kare yanlÄ±ÅŸ alarmÄ±). Test setindeki skor ve kutu alanÄ± daÄŸÄ±lÄ±mÄ± eÄŸitimle birebir uyumlu Ã§Ä±ktÄ±.
   - Ã‡Ä±ktÄ± dosyasÄ±: `features/gdino_detections.npz` (Kaggle'a da private dataset `semihutkucanverdi/seng460-gdino-boxes` olarak yÃ¼klendi).

---

## 3. EÄŸitilen ve Ã‡Ä±karÄ±lan TÃ¼m Modellerin Tekil CV SkorlarÄ±

TÃ¼m skorlar aynÄ± 5-fold `StratifiedGroupKFold` bÃ¶lmesi Ã¼zerinde Ã¶lÃ§Ã¼ldÃ¼:

| Model / Ã–zellik | Nerede Ã‡alÄ±ÅŸtÄ± | TÃ¼r / GÃ¶rÃ¼nÃ¼m | Boyut | 5-Fold Grup CV (Macro F1) |
| :--- | :--- | :--- | :---: | :---: |
| **`DINOv2-Giant-Reg4` (1.1B)** | Kaggle GPU (`seng460-crop-giant`) | Saf kÄ±rpÄ±k, 4-view TTA (LR) | 3072 | **0.90483** |
| `DINOv2-Large` | Yerel RTX 4060 ([extract_crops.py](src/extract_crops.py)) | Saf kÄ±rpÄ±k, 2-view TTA (LR) | 2048 | 0.89869 |
| `DINOv2-Large-Reg4 (448)` | Kaggle GPU (`seng460-crop-giant`) | Saf kÄ±rpÄ±k, 4-view TTA (LR) | 2048 | 0.89816 |
| **`ConvNeXt-Large` 5-Fold FT** | Yerel RTX 4060 ([train_crop.py](src/train_crop.py)) | **Saf kÄ±rpÄ±k uÃ§tan uca FT**, 4-view TTA | CNN | **0.89691** *(foldlar: 0.894, 0.891, 0.909, 0.897, 0.892)* |
| `EVA-02-Large (448)` | Yerel RTX 4060 | Saf kÄ±rpÄ±k, 2-view TTA (LR) | 1024 | 0.88956 |
| `Swin-Large (384)` | Kaggle GPU (`seng460-crop-giant`) | Saf kÄ±rpÄ±k, 4-view TTA (LR) | 1536 | 0.88056 |
| `ConvNeXt-XXLarge` (846M) | Kaggle GPU (`seng460-crop-giant`) | Saf kÄ±rpÄ±k, 4-view TTA (LR) | 3072 | 0.87634 |
| `ConvNeXt-Large (384)` | Yerel RTX 4060 | Saf kÄ±rpÄ±k, 2-view TTA (LR) | 1536 | 0.86849 |
| `SigLIP2-SO400M (384)` | Yerel RTX 4060 | Saf kÄ±rpÄ±k, 2-view TTA (LR) | 1152 | 0.85722 |
| `BioCLIP-2` | Yerel RTX 4060 | Saf kÄ±rpÄ±k, 2-view TTA (LR) | 768 | 0.82631 |
| `probe_crop5_lr` / `probe_crop5_mlp` | Yerel ([eval_crops_v2.py](src/eval_crops_v2.py)) | 5 kÄ±rpÄ±k modeli birleÅŸik (LR / 3-seed MLP) | 6552 | 0.89762 / 0.90261 |
| `probe_crop9_giant_lr` | Yerel ([eval_giant_crops.py](src/eval_giant_crops.py)) | 9 kÄ±rpÄ±k modeli + `det_tabular` (LR) | 14232 | 0.90444 |
| **`ensemble_purecrop_wavg_v1`** | Yerel ([build_ensemble_v1.py](src/build_ensemble_v1.py)) | **9 kÄ±rpÄ±k modeli + `ConvNeXt-L` 5-fold FT** | Ensemble | **0.91118** â†’ **Public `0.861`** |

*(AyrÄ±ca Kaggle GPU'da `seng460-full-embeddings` ile `DINOv2-Giant-Reg4`, `SigLIP2-SO400M`, `EVA-02-L`, `ConvNeXt-L` tam-gÃ¶rÃ¼ntÃ¼ Ã¶zellikleri de Ã§Ä±karÄ±lÄ±p `features/` iÃ§ine hizalandÄ±; ancak saf kÄ±rpÄ±k yaklaÅŸÄ±mÄ± yeni kameralarda Ã¼stÃ¼n olduÄŸu iÃ§in ana ensemble'a katÄ±lmadÄ±.)*

---

## 4. Denenip CV ile Elenen Fikirler (Bilimsel Kontroller)

Her fikir Ã¶nce 5-fold Group CV'de test edildi; fayda saÄŸlamayanlar doÄŸrudan elendi:

- **Sert 300/sÄ±nÄ±f daÄŸÄ±lÄ±m dengeleme (Post-processing):** OOF F1'i `0.9003 â†’ 0.8906` (`-0.0097`) dÃ¼ÅŸÃ¼rdÃ¼. Sebep: Snapshot Serengeti dizin etiketleme gÃ¼rÃ¼ltÃ¼sÃ¼ yÃ¼zÃ¼nden bazÄ± kareler boÅŸ olsa da hayvan etiketi taÅŸÄ±yor; zorla sÄ±nÄ±f sayÄ±sÄ± eÅŸitlemek emin tahminleri bozuyor.
- **Kamera-kÃ¼mesi ortalama Ã§Ä±karma (Background subtraction):** `alpha=0.2..0.8` arasÄ± OOF F1'i `0.8993 â†’ 0.8842` dÃ¼ÅŸÃ¼rdÃ¼. Sebep: BazÄ± kamera kÃ¼melerinde tek bir tÃ¼r baskÄ±n olduÄŸu iÃ§in ortalama Ã§Ä±karmak tÃ¼r sinyalini de siliyor.
- **KÄ±rpÄ±k + Tam gÃ¶rÃ¼ntÃ¼ birleÅŸimi (`crop+full`):** CV'yi `0.8962 â†’ 0.9034` artÄ±rmasÄ±na raÄŸmen Kaggle Public'i `0.836 â†’ 0.834` dÃ¼ÅŸÃ¼rdÃ¼; tam gÃ¶rÃ¼ntÃ¼ arka plan kÄ±sayolu taÅŸÄ±yor.
- **Log-olasÄ±lÄ±k Meta-Stacker (`C=0.003`):** OOF `0.9085` aldÄ±; sade aÄŸÄ±rlÄ±klÄ± olasÄ±lÄ±k ortalamasÄ±nÄ±n (`0.9112`) gerisinde kaldÄ±ÄŸÄ± iÃ§in kullanÄ±lmadÄ±.

---

## 5. Åu An Arka Planda Ã‡alÄ±ÅŸanlar (Final GÃ¶nderim HazÄ±rlÄ±ÄŸÄ±)

Son **1 gÃ¶nderim hakkÄ±mÄ±z** iÃ§in iki bÃ¼yÃ¼k gÃ¼Ã§lendirme paralel Ã§alÄ±ÅŸÄ±yor:

1. **Yerel RTX 4060 â€” 5-Fold `EVA-02-Large` (`336Ã—336`) Hayvan-KÄ±rpÄ±ÄŸÄ± Fine-Tuning:**
   - [train_crop.py](src/train_crop.py) ile `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` eÄŸitiliyor.
   - Ä°lk epoch'ta bile `val_f1 = 0.86206` aldÄ± (`ConvNeXt-Large` ilk epoch'ta `0.82156` idi â€” Ã§ok daha gÃ¼Ã§lÃ¼ baÅŸlÄ±yor!).
   - Tahmini bitiÅŸ: ~17:15 (23:55 kapanÄ±ÅŸÄ±na 6.5+ saat kala).
2. **Kaggle GPU â€” `semihutkucanverdi/seng460-crop-more-giants`:**
   - 4 ek farklÄ± mimariden 4-view hayvan-kÄ±rpÄ±ÄŸÄ± Ã¶zellikleri Ã§Ä±karÄ±lÄ±yor:
     - `SigLIP-v1 SO400M-384` (`vit_so400m_patch14_siglip_384`)
     - `EVA-02-Large-448` (4-view multi-padding)
     - `OpenAI CLIP ViT-L/14-336` (ilk kez saf hayvan kÄ±rpÄ±ÄŸÄ± Ã¼zerinde)
     - `CAFormer-B36-384` (Conv + Attention hibrit mimari)

### Sonraki AdÄ±m (Otomatik Devam, Onay Olmadan Submit Yok)
- Bu iki iÅŸ bittiÄŸinde **tÃ¼m 13+ saf-kÄ±rpÄ±k model** Ã¼zerine Ã§ok-tohumlu dÃ¼zenli **Dev MLP** eÄŸitilip, **5-fold `EVA-02-Large` FT + 5-fold `ConvNeXt-Large` FT + Dev Saf-KÄ±rpÄ±k Ensemble** birleÅŸtirilecek (hedef CV `0.920+`, Public LB `0.875â€“0.885+`).
- Son 1 gÃ¶nderim hakkÄ± **senin onayÄ±n olmadan kullanÄ±lmayacak**; final CV sonuÃ§larÄ± ve karÅŸÄ±laÅŸtÄ±rmalÄ± raporla birlikte sunulacak.

---

## 6. Kurallara Uyum Ã–zeti
- **YalnÄ±zca herkese aÃ§Ä±k pretrained aÄŸÄ±rlÄ±klar** kullanÄ±ldÄ± (`GroundingDINO-base`, `DINOv2`, `EVA-02`, `ConvNeXt`, `Swin`, `SigLIP/SigLIP2`, `CLIP`, `BioCLIP-2`, `CAFormer`).
- **MegaDetector kullanÄ±lmadÄ±**; hiÃ§bir harici Snapshot Serengeti / Snapshot Safari gÃ¶rÃ¼ntÃ¼sÃ¼ veya etiketi kullanÄ±lmadÄ±.
- **Test verisi elle etiketlenmedi**, pseudo-labeling uygulanmadÄ±.
- **Final seÃ§imi hatÄ±rlatmasÄ±:** YarÄ±ÅŸma kapanmadan Ã¶nce Kaggle *Submissions* sekmesinden 2 final gÃ¶nderimi manuel seÃ§meyi unutmayalÄ±m (en iyi 2 aday: `0.861` + final mega-ensemble).

