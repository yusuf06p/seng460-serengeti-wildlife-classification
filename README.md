# SENG460 — Snapshot Serengeti Kapan Kamerası Vahşi Yaşam Sınıflandırması

Snapshot Serengeti kapan kamerası görselleri üzerinde 6 sınıflı (`empty`, `gazellegrants`, `gazellethomsons`, `hartebeest`, `impala`, `wildebeest`) görüntü sınıflandırma çalışması.

## Proje Özeti
- **Veri Seti:** 6.000 eğitim (sınıf başı 1.000 dengeli), 1.800 test görseli (`384×288` RGB JPG).
- **Değerlendirme Metriği:** Macro F1.
- **En İyi Public LB Skoru:** **`0.883`** (5-Fold OOF Macro F1: **`0.9202`**, Yabancı Kamera F1: **`0.9108`**).

## Öne Çıkan Yöntemler
1. **MegaDetector v5a Akıllı Kırpma & Dual-View:** Uzak/küçük hayvanları tespit edip `4.0×` zoom'a kadar kırpma + tam görsel (alt 14px kamera/tarih şeridi temizlenmiş) olasılıklarını birleştirme.
2. **Biyolojik Ön-Eğitim & 2 Aşamalı Fine-Tuning (LP-FT + LLRD):** `EVA-02 Large iNat21` ve `ViT-Large DataComp-XL iNat21` omurgalarında 1 epoch Linear Probe head warmup + katman bazlı öğrenme oranı azaltımı (LLRD).
3. **Kamera-Kümeli `StratifiedGroupKFold(5)`:** `32×24` sahne parmak iziyle aynı kamera arka planlarını tek fold'da toplayarak sıfır kamera sızıntılı doğrulama.
4. **Top-2 Epoch Checkpoint Soup (SWA):** Fold içindeki en iyi 2 epoch ağırlığının ortalaması.

## Klasör Yapısı
- `notebooks/` — Colab eğitim ve analiz notebook'ları.
- `notebooks/_generators/` — Notebook'ları üreten Python generator script'leri.
- `exp*/scores.json` — Her deneyin 5-fold OOF metrikleri ve konfigürasyon özetleri.
- `PROJE_DURUMU.md` — Detaylı deney geçmişi, hata analizleri ve bulgular.
