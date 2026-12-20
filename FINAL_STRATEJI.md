# SENG460 – Durum analizi ve final stratejisi

14 Aralık 2026, 20:05. Kapanış 23:55. **Kalan hak: 1.** Bu belge başka bir agent'ın incelemesi için yazıldı.
Sayılar `exp*/` içindeki `oof_probs*.csv` ve `test_probs*.csv` dosyalarından yeniden hesaplandı. LB skorları proje raporlarından, Utku'nun sayıları kendi raporundan alındı; onun tahmin dosyaları bizde yok.

## 1. Özet

- **En iyi skorumuz: Public LB 0.883, OOF 0.9202** (`SUB_14DEC_NB12_4_HYBRID_eva10x_12full12_ens4.csv`). 1. sıra 0.884.
- **exp14 henüz eğitilmedi.** Yalnızca `notebooks/12_eva02_camgkf_soup_colab.ipynb` içinde hazır bir ayar olarak duruyor.
- **exp14 iyi bir bahis ama garanti değil.** En yakın örneği exp12'yi karışıma koyunca OOF 0.9202 → 0.9203 oluyor. Yalnızca OOF'a dayanan simülasyon 0.001 artış için ~%37 diyor; exp12'nin LB'deki düşüşü hesaba katılınca benim tahminim **%25–30**. exp14 bu yüzden karışıma **şartlı** giriyor (§6, sınama).
- **Utku'dan alınacak en değerli fikir:** kırpılmış görsellerde donuk DINOv2-Giant + lojistik regresyon. Bizde bu türden hiç model yok, A100'de 10–15 dk sürmesi beklenir.
- **Öneri (20:15'te değişti):** son hakkın ana adayı **Utku'nun hazır tahminlerini EVA modellerimize katmak**. exp14 yalnızca yan deney; sınamayı geçmezse kullanılmaz.

## 2. Nereden nereye geldik

| Adım | Yaklaşım | OOF | Public LB | Ne öğrendik |
|---|---|---|---|---|
| exp02 | EffNetV2-S, 384×512 | 0.8800 | 0.811 | Zayıf |
| exp07 | CLIP ConvNeXt-B | 0.8850 | 0.818 | Tek başına zayıf, karışımda faydalı |
| exp08 | ConvNeXt-S + MegaDetector kırpma | 0.8963 | 0.829 | Tek başına zayıf, tamamlayıcı |
| exp01+02 | eşit karışım | 0.8945 | 0.830 | Zayıf modeli eşit ağırlıkla katmak zarar |
| exp03 | exp01 + pseudo-label | 0.8913 | 0.838 | Kazanç yok |
| exp01 | ConvNeXt-S | 0.8946 | 0.839 | İlk sağlam taban |
| ens050 | exp01 + exp08 | 0.9010 | 0.847 | **Kırpma + tam görüntü tamamlayıcı** |
| ens4 | exp01+03+07+08 | 0.9024 | 0.854 | Çeşitlilik işe yarıyor |
| **exp10** | **EVA-02-L iNat21, LP-FT + LLRD, çift görüş** | 0.9139 | **0.881** | **En büyük sıçrama: tek modelle +0.027** |
| w60 / geom75 | exp10 + ens4 | 0.9164 | 0.881 / 0.882 | Küçük katkı |
| exp11 | ConvNeXt-L iNat21, 336×448 | 0.9058 | 0.809 | LB'de çöktü |
| exp10+11+ens4 | karışım | 0.9186 | 0.871 | exp11 aşağı çekti |
| exp10+12 | ViT-L DataComp iNat21, 336×448 ile | 0.9194 | 0.858 | OOF yüksek, LB düşük |
| PURE | exp10 + exp13 | 0.9175 | 0.880 | |
| CONS | + ens4 | 0.9195 | 0.882 | |
| **HYBRID** | **+ %12 exp12_full** | **0.9202** | **0.883** | En iyi |

Çalıştırılmayanlar: exp04, 05, 06, 09, 14. exp12 ve exp13 tek başına yüklenmedi.
Rapor dün gece 3 hak kaldığını yazıyor, şimdi 1 var. **Aradaki 2 yüklemenin kaydı yok**; Kaggle'daki Submissions listesinden bakılmalı.

## 3. Şu an neredeyiz

### 3.1 Karışım doyuma yaklaştı
- HYBRID 6000 görselin 475'inde yanılıyor. **Bunların 207'sini dokuz modelin hiçbiri bilemiyor.**
- En büyük hata: Grant ceylanını impala sanmak (134 görsel). Sınıf F1'leri: grants 0.819, impala 0.899, thomsons 0.929, empty 0.946, hartebeest 0.952, wildebeest 0.977.
- exp12'yi hangi ağırlıkla katarsak katalım OOF 0.919–0.920 arasında kalıyor.
- Ağırlığı fold'lar içinde seçip dışarıda ölçünce OOF **0.9183**'e düşüyor. Yani OOF'a bakarak ağırlık aramak ezberletiyor; **ağırlıklar baştan sabitlenmeli.**

### 3.2 0.001'lik farklar gürültü
- HYBRID ile CONS testte yalnızca 9 görselde ayrılıyor. OOF farkı +0.0007, %95 aralığı [−0.0011, +0.0025].
- 540–900 görsellik bir public kesitte bu iki dosya arasındaki farkın rastgele oynaması ±0.002–0.003.
- OOF'u 0.913'ün üstündeki 8 submission'da OOF ile LB arasında artık pozitif ilişki yok (−0.34). OOF, zayıfı güçlüden ayırıyor ama güçlüleri kendi içinde sıralayamıyor.
- **0.882 / 0.883 / 0.884 fiilen aynı seviye.** Sonucu Private LB belirleyecek.

### 3.3 Public ve private farklı kameralardan
Utku'nun notebook'u public ve private kısımların farklı kameralardan geldiğini söylüyor (yarışma sayfasından teyit edilmeli). exp11'in düşüşü de bunu destekliyor: public, testin temsili bir örneği gibi davranmıyor. Yani public'te 1. olmak private'ta 1. olmak demek değil.

### 3.4 Önceki raporlardaki dört iddiaya düzeltme
1. **"336×448 büyütme LB'yi düşürdü" kanıtlanmadı.** Native exp07'nin CV–LB farkı (−0.067), büyütülmüş exp02 ile (−0.069) aynı. exp11 ve exp12'de çözünürlükle birlikte omurga da değişti. **exp14 tam olarak bunu ayırır:** exp12 ile aynı omurga, native çözünürlük. (Fold bölmesi, epoch sayısı ve soup da değiştiği için temiz bir ablasyon değil.)
2. **"exp12_full büyütülmemiş" doğru değil.** O da 384×274'ten 448×336'ya büyütülüyor. 0.882 → 0.883 artışı gürültü içinde olduğundan exp12 ailesinin işe yaradığına kanıt sayılmaz.
3. **exp13 "sıfır kamera sızıntılı" değil.** Raporun kendisi çapraz-fold yakın benzerliği %11.3 veriyor. Yalnızca daha az sızıntılı.
4. **Public'in testin %15–30'u olduğu kanıtlanmadı.** Gösterilen şey, public'in temsili olmadığı.

## 4. Utku'nun çalışması

| # | Yaklaşım | CV | LB |
|---|---|---|---|
| 1 | Tam görüntü DINOv2-B fine-tune + probe | 0.9140 | 0.828 |
| 2 | Tam görüntü DINOv2-L + CLIP, donuk | 0.8943 | 0.835 |
| 3 | Aynısı, 672 px | 0.9003 | 0.835 |
| 4 | Kırpılmış DINOv2-L + BioCLIP2 | 0.8962 | 0.836 |
| 5 | Kırpılmış + tam görüntü | 0.9034 | 0.834 |
| 6 | 5 omurga, kırpılmış, LR + MLP | 0.9037 | 0.844 |
| 7 | **9 omurga + ConvNeXt-L fine-tune** | 0.9112 | **0.861** |

Skor olarak 0.022 gerimizde, ama yolu bizimkinden farklı. CV'ler farklı fold'larda ölçüldüğü için bizimkilerle birebir kıyaslanamaz. Raporundaki 13+ modelli final karışımının sonucu branch'te yok.

| Utku'da olan, bizde olmayan | Değeri | Karar |
|---|---|---|
| **Donuk DINOv2-Giant + LR** (tek başına CV 0.9048) | Ön-eğitimi (etiketsiz) ve öğrenme biçimi bizimkilerden farklı; hataları da farklı olabilir. Ucuz. | **Al (2. iş)** |
| İki farklı pay ile kırpma TTA'sı | Yeniden eğitim istemiyor, kazancı ölçülmedi | Yalnızca DINOv2-G'de kullan |
| GroundingDINO dedektörü | Bizde kırpılmayan 1659 hayvan var, hataların 195'i orada. Ayrıca MegaDetector yasaklanırsa yedek yol. | Bu gece değil |
| Mixup/CutMix, gri tonlama, random erasing | Yabancı kameraya yardım edebilir, bizde denenmedi | Bu gece değil |
| BioCLIP2, SigLIP2, Swin, ConvNeXt-XXL probe'ları | Tek başına DINOv2-G'den zayıf (0.826–0.881) | Alma |
| Alt şeridi 18 px kesmek (bizde 14) | Baktığım tek örnekte şerit ~15–16 px, bizde 1–2 px kalıyor olabilir | Küçük etki, şimdi dokunma |

**Utku'nun "tam görüntü zarar veriyor" sonucu bize uygulanmamalı.** Dayandığı fark 0.002, gürültü sınırında. Bizde tam görüntüyü çıkarmak OOF'u 0.9195'ten 0.9176'ya düşürüyor.

## 5. exp14 nedir

| | exp12 (yapıldı) | **exp14 (yapılacak)** |
|---|---|---|
| Omurga | ViT-L/14 DataComp-XL → iNat21 | aynı |
| Çözünürlük | 336×448 | **294×392** (exp10 ve exp13 gibi) |
| Fold | Stratified | **Kamera-kümeli** (exp13 ayarı) |
| Epoch / ağırlık | 10, en iyi epoch | 9, en iyi iki epoch'un ortalaması |
| Süre (A100) | 58 dk (ölçüldü) | ~38–40 dk (tahmin) |

**Neden bu model?** Karışımın ana gücü olan exp10 ve exp13 aynı omurga; hata korelasyonları 0.76. exp12 ailesinin onlarla korelasyonu 0.68–0.70. Güçlü ve biraz farklı bir üçüncü ses ekliyor.

**Ne bekliyoruz?** Vekil olarak exp12'yi %25 ağırlıkla koyunca:
- OOF 0.9203 (HYBRID 0.9202), LogLoss 0.2907 (HYBRID 0.2932; düşük olan iyi).
- Testte HYBRID'den yalnızca 7 görselde ayrılıyor.
- Simülasyonda LB'nin en az 0.001 artma ihtimali ~%37, en az 0.001 düşme ihtimali ~%33.

**Bu vekil fazla iyimser.** OOF, exp12'nin LB'deki düşüşünü (%50 ağırlıkla 0.858) göremiyordu. Düşüşün sebebi çözünürlükse exp14 bunu düzeltir, omurgaysa düzeltmez. Hangisi olduğunu bilmiyoruz.

**Düşüşün izi:** 0.858'lik dosya, dört iyi dosyamızın (geom75, PURE, CONS, HYBRID) hepsinden **10 test görselinde** ayrılıyor. Bu 10 görselde iyi dosyalarla aynı cevabı verme sayısı: exp10 9, exp03 ve exp08 8, exp01 ve exp13 7, exp07 6, exp11 5, **exp12 0**. Yani exp12 burada tek başına kalıyor.

| exp12'nin karışımdaki ağırlığı | 0.12 | 0.15 | 0.20 | 0.25 | 0.30 | 0.50 |
|---|---|---|---|---|---|---|
| 10 görselden kaçında exp12'nin cevabı kazanıyor | 0 | 0 | 1 | 2 | 5 | 9 |

Doğru cevapları bilmiyoruz ve örnek küçük; bu kanıt değil, uyarı işareti.

## 6. Final planı

### Ana yol – Utku'nun tahminleri (eğitim yok)
Kullanıcıya göre aynı takımdalar ve hoca takım üyelerinin ayrı submission yapmasına izin vermiş; bu yüzden tahminleri kullanılabilir.
- **Neden:** 0.861 ile LB'de sınanmış, ens4'ten (0.854) güçlü. Omurgaları, dedektörü ve fold'ları bizimkilerden farklı. exp12 ailesinden hiçbir şey içermiyor.
- **Gereken:** `features/` içindeki `oof_*.npy`, `testprob_*.npy`, `ft_*_fold*.npy`; `submissions/ensemble_purecrop_wavg_v1.csv`; `train.csv` ve `sample_submission.csv` (npy dosyalarında `id` yok, sıra buradan geliyor).
- **Doğrulama:** 0.861'lik dosya ve CV 0.9112 birebir yeniden üretilmeli. Üretilemezse kullanılmaz.
- **Sabit ağırlıklar (aday U):** exp10 0.33, exp13 0.33, Utku 0.18, ens4 0.16. exp12 yok.
- **Katkısı henüz ölçülmedi**, dosyalar gelince OOF'ta bakılacak. Aşağıdaki 3. karar kuralı bunun için de geçerli.

### Yan iş 1 – exp14 (deney, sınamayı geçerse)
Notebook 12'yi değiştirmeden kullan; kod exp13'te sorunsuz çalıştı. İlk hücrede tek değişiklik:
```python
PRESET = 'exp14_vitl_native294_camgkf'
```
A100 + Run all. **Son hücrenin ürettiği karışım CSV'leri kullanılmayacak:** exp13'ü içermiyorlar ve exp13'ün dosyalarıyla aynı adı taşıyorlar.

### Yan iş 2 – Donuk DINOv2-Giant (yalnızca Utku'nun dosyaları gelmezse; onun karışımında zaten var)
- `vit_giant_patch14_reg4_dinov2.lvd142m`, 294×392, eğitim yok.
- Bizim `crops_v2.csv` kırpmaları (iki pay) + tam görüntü, yatay çevirmeli.
- CLS + ortalama patch özelliği → StandardScaler → LR, `C=0.002` sabit (Utku'nun değeri).
- **exp13'ün `folds_assignment.csv` fold'ları** kullanılacak; test için 5 fold modelinin ortalaması.
- Süre tahmini 10–15 dk (ölçülmedi). Notebook henüz yazılmadı.
- Utku'nun dosyalarına ihtiyaç yok.

### Utku'nun dosyaları gelmezse kullanılacak karışımlar
Ağırlıklar sonuçlara bakmadan sabitlendi, logaritmik ortalama:

| | exp10 | exp13 | exp14 | DINOv2-G | ens4 |
|---|---|---|---|---|---|
| **A** (yalnızca exp14) | 0.335 | 0.335 | **0.15** | – | 0.18 |
| **B** (ikisi de) | 0.285 | 0.285 | 0.15 | 0.12 | 0.16 |
| **C** (exp14 elenirse) | 0.36 | 0.36 | – | 0.12 | 0.16 |

exp12_full çıkarılıyor. exp14 0.15'te tutuluyor, çünkü exp12 bu ağırlıkta 10 şüpheli görselin hiçbirini değiştiremiyordu. B ve C'nin ağırlıkları ölçülmedi, muhakemeyle seçildi.

**exp14 sınaması (karışımdan önce):** exp14'ün tek başına tahminlerine 10 şüpheli görselde bakılır.
- **En az 6'sında iyi dosyalarla aynıysa** exp12'nin hatasını tekrarlamıyor demektir, karışıma girer (A veya B).
- **5 veya daha azsa** girmez; DINOv2-G varsa C kullanılır. O da yoksa yeni bir dosya yüklemek için sebep kalmaz, HYBRID + CONS seçili kalır.

### Karar kuralı
1. **Sağlamlık:** 1800 satır, doğru `id` sırası, HYBRID'in OOF 0.9202'si yeniden üretiliyor.
2. **exp14 tek başına OOF ≥ 0.908 değilse veya sınamayı geçemezse** karışıma girmez. **DINOv2-G için sınır 0.890.**
3. **Karışımda OOF ≥ 0.919 ve LogLoss < 0.2932** ise yüklenir. İkisi de geçerse LogLoss'u düşük olan seçilir.
4. Son hakkı kullanmak mevcut skorları bozmaz, çünkü final dosyalarını elle seçiyoruz. Ama 2 ve 3'ü geçen aday yoksa sırf kullanmış olmak için yükleme yapılmaz.

### Final iki seçim
- **Seçim 1:** HYBRID (0.883).
- **Seçim 2:** yeni karışım, public LB'si **≥ 0.875** ise. Değilse CONS (0.882) kalır.
- **Gerekçe:** HYBRID ve CONS testin %99.5'inde aynı, yani birlikte gerçek bir sigorta değiller. Yeni karışım biraz daha farklı olur. Sınırın 0.875 olması, gürültü kadar düşüşü hoş görüp exp12'deki gibi bir çöküşü elemek için.

### Saatler
| Saat | İş |
|---|---|
| 20:15 | exp14 başlasın |
| ~21:15 | exp14 biter, CSV'ler iner |
| ~21:40 | DINOv2-G biter (yapılırsa) |
| 22:00 | Karışım ve karar |
| **22:30** | Yeni iş başlatma sınırı |
| **23:00** | Yükleme ve final seçimleri tamam |

**exp14 ile DINOv2-G arasında seçim gerekirse** exp14 önce: kodu hazır ve sınaması net.

**A100 gelmezse:** L4'te exp14 muhtemelen 2–3 saat sürer. O durumda exp14'ü bırak, yalnızca DINOv2-G yap. exp14 yarıda kalırsa en az 3 fold ile devam edilebilir.

## 7. Riskler

1. **MegaDetector (düşük risk, gri alan).** Kural metni: "only publicly available pretrained weights are allowed; using other Snapshot Serengeti / Snapshot Safari images or labels is NOT allowed." MegaDetector herkese açık hazır ağırlık, biz ek görsel veya etiket kullanmadık; metne göre izinli görünüyor. Gri nokta: Utku'nun notuna göre ağırlıklar Snapshot Serengeti görselleriyle de eğitilmiş. Son söz hocanın. exp08 ve exp10–14 onu kullanıyor; onsuz en iyi submission exp01 (0.839). Raporda açıkça yazılmalı.
2. **Takım durumu.** Kullanıcıya göre çözüldü: aynı takım, ayrı submission'a hoca izin vermiş.
3. **Küçük beklenen kazanç.** Plan 0.884'ü garanti etmiyor; asıl faydası private için daha çeşitli bir ikinci seçim.

## 8. İnceleyecek agent'a sorular

1. Kalan sürede exp14'ten daha yüksek beklentili, 60 dakikadan kısa bir seçenek var mı?
2. DINOv2-G'nin 0.12 ağırlığı makul mü, yoksa ens4'ün payından mı alınmalı?
3. Seçim 2 için 0.875 sınırı doğru mu, yoksa LB'ye bakmadan yeni karışım mı seçilmeli?
4. Notebook 12'de exp14'e özgü bir hata görüyor musun? exp13 aynı kodla sorunsuz bitti.
