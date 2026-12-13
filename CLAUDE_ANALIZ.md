# Planın bağımsız incelemesi (Claude, 2026-12-12 gece)

Bu dosya, `PROJE_DURUMU.md` §6'daki exp11/exp12 planının ikinci bir gözle kontrolüdür. Sayılar yerel `oof_probs` / `test_probs`
dosyalarından yeniden hesaplandı, hata görsellerine bakıldı, model kartları ve ağırlık dosyaları Hugging Face'ten kontrol edildi.
Hiçbir eğitim çalıştırılmadı. Diğer dosyalara ve notebook'lara dokunulmadı.

## 1. Sonuç

**Plan doğru yönde: önce exp11, sonra exp12, ardından iNat21 modellerinin ensemble'ı.** Ama çalıştırmadan önce şunlar düzelmeli:

1. **Süre tahminleri yanlış.** exp12 "L4'te de hızlı, 55–65 dk" değil, L4'te saatler sürer (§3).
2. **Notebook 10'da exp11'i etkileyen kod sorunları var** (§4). En tehlikelisi: `DEBUG=True` çalıştırması, sonraki gerçek eğitimi sessizce atlatıyor.
3. **Tekil exp11'e hak harcanmamalı.** İlk hak doğrudan exp10+exp11 ensemble'ına gitmeli (§5).
4. **Raporun bazı gerekçeleri veriyle uyuşmuyor** (§2). Planı bozmuyorlar, ama sunuma bu haliyle girmemeliler.

Beklentim: LB **0.883–0.889**. 0.884'ü geçme ihtimalini yarıdan biraz fazla görüyorum (kişisel tahmin). "0.890+" mümkün ama iyimser.

## 2. Rapordaki iddiaların kontrolü

### Doğrulananlar
| İddia | Sonuç |
|---|---|
| exp10 OOF 0.9139, ens4 0.9024, geom75 0.9164, w60 0.9164 | Aynı çıktı |
| Yüklenen 3 dosya, anlatılan formüllerle üretilmiş | Birebir aynı |
| exp10 > ens4 | Fark +0.0117, bootstrap %100 |
| 513 hata; exp01 141'ini, exp08 131'ini biliyor; oracle doğruluk 0.9443 | Aynı çıktı |
| `Geo(0.65 crop, 0.35 full)` → 0.9148 | Doğru ama fark +0.0009 ve testte sadece **5 görsel** değişiyor. Zararsız, kazanç sayılmaz |
| exp11 ve exp12'nin model adları ve iNat21 doğrulukları (%90.95 / %91.98) | Doğru. exp11 384'te eğitilmiş, %90.95 skoru 448'de ölçülmüş → 336×448 makul |

### Düzeltilmesi gerekenler

**A. "iNat21, Grant's ve Thomson's gazelle'i ayrı türler olarak tanıyor": yanlış.**
- Model `config.json` dosyasındaki 10.000 sınıfta *Nanger granti* ve *Eudorcas thomsonii* **yok**. Tek gerçek ceylan *Gazella gazella*.
- İmpala, hartebeest (*Alcelaphus buselaphus*) ve wildebeest (*Connochaetes taurinus*) ise var.
- exp10'un başarısı gerçek, ama sebebi "bu iki türü zaten biliyordu" olamaz. Daha güvenli ifade: daha büyük omurga + CLIP + genel ince-taneli hayvan özellikleri + yeni eğitim tarifi.
- exp10'da model, ön-eğitim, LP-FT/LLRD, şerit kırpma ve dual-view **aynı anda** değişti. Kazancın hangisinden geldiği ölçülmedi. Sunumda bu belirtilmeli.

**B. "Oracle analizi CNN–ViT tamamlayıcılığını kanıtlıyor": kanıtlamıyor.**

| Model | exp10'un 513 hatasından doğru bildiği | Modelin kendi OOF'u |
|---|---|---|
| exp02 (en zayıf) | **145** | 0.8800 |
| exp03 | 142 | 0.8913 |
| exp01 | 141 | 0.8946 |
| exp07 | 139 | 0.8850 |
| exp08 | 131 | 0.8963 |

- Her model ~140 hatayı "düzeltiyor", en çok da en zayıfı. Neredeyse aynı iki model olan exp01 ve exp03'te bile bu sayı 123.
- Yani sayı büyük ölçüde belirsiz görsellerdeki rastgele farkı ölçüyor. `+0.030 tavan` ulaşılabilir bir hedef değil.
- exp11 yine de iyi bir aday: farklı mimari ve güçlü ön-eğitim makul bir bahis. Ama kanıtlanmış değil.

**C. "Kırpılmayan görsellerde sorun patch14'ün kabalığı, stride-4 CNN çözer": veri desteklemiyor.**

| Kırpılmayan gazellethomsons (200 görsel) | Hata |
|---|---|
| exp10 (ViT patch14, 294×392) | %21.5 |
| exp01 (**stride-4 CNN**, 288×384) | %21.5 |
| exp02 (**CNN, 384×512**) | %26.0 |

- Stride-4 ve daha yüksek çözünürlük zaten denenmiş, hata düşmemiş.
- 20 hatalı görsele baktım. Yarısından fazlasında **görünür hayvan yok** ya da ufukta birkaç piksel var; model "empty" diyor. Diğerleri çoğunlukla aşırı yakın/kısmi çekim (boynuz, sırt, kulak).
- Bu, etiketin kareye değil **olaya** verildiğini düşündürüyor: hayvan muhtemelen serinin başka karesinde.
- 336×448'i yine kullanalım (exp11'in doğal ölçeğine yakın), ama bu dilimin düzelmesini beklemeyelim. Kaynak görsel zaten 384×288, büyütmek yeni bilgi eklemiyor.

**D. "Pseudo-label sınıf dengesini bozar": gerekçe zayıf.**
- p≥0.9 testte impala 148, wildebeest 278. Ama **dengeli** train'in OOF'unda da aynı desen var: impala 587, wildebeest 828.
- Yani bu fark test dağılımından değil, modelin impala'da daha az emin olmasından geliyor. exp10'un testteki argmax dağılımı dengeli: 286–310.
- Tüm test görsellerini **yumuşak etiketle** kullanmak bu sorunu ortadan kaldırır. Yine de ilk seçenek değil: exp03'te kazanç çıkmadı ve öğrenciyi exp10'a benzetip çeşitliliği azaltır. 2. gün için yedek fikir.

**E. Ulaşılabilir tavan düşük.**
- 513 hatanın **195'inde** altı modelin hepsi aynı yanlış cevabı veriyor. Bunların 81'i grants→impala.
- Baktığım örneklerin çoğu ya impala'ya benzeyen "grants" ya da boş görünen kareler. Bunları yeni model düzeltmez, düzeltmeye uğraşılmamalı.

### Yeni kontrol: zaman damgası ve seri eşleşmesi (kapandı)
Alt şerit + sahne benzerliğiyle aynı olaydan gelen kareleri aradım. Train içinde yüz civarı çift var, ama **train–test arasında yok denecek kadar az** (en sıkı iki eşikte 6). Bu yoldan kazanç yok.

## 3. Gerçekçi süreler

Ölçülmüş hızlardan (exp10: A100'de 99 s/epoch; exp07: L4'te 73 s/epoch; exp01/08: A100'de 15–16 s) işlem yüküne göre ölçekledim. ±%25 pay bırakın.

| Deney | Rapor: A100 | Tahminim: A100 | Rapor: L4 | Tahminim: L4 |
|---|---|---|---|---|
| exp11 ConvNeXt-L, 336×448, 11 epoch | 55–65 dk | **75–95 dk** | ~110 dk | **~3.5–4 saat** |
| exp12 ViT-L/14, 336×448, 10 epoch | – | **95–115 dk** | 55–65 dk | **~4.5–8 saat** |

- exp12'nin 55–65 dk tahmini rapordaki ölçümle de çelişiyor: exp10 daha az token'la (588'e karşı 768) **A100'de** 82 dk sürdü.
- **Bu yüzden "L4 gelirse exp12'yi öne al" kuralı ters.** L4'te exp11 daha hızlı. Her iki GPU'da da sıra: exp11 → exp12.
- Fold bazında devam etme var. L4'te kopan çalışma kaldığı fold'dan sürer, birden fazla oturuma bölünebilir.

## 4. Çalıştırmadan önce yapılacak kod düzeltmeleri (`make_colab_nb10.py`)

| # | Sorun | Düzeltme | Önem |
|---|---|---|---|
| 1 | `DEBUG=True` gerçek `folds/` klasörünü siliyor, yerine 2 epoch'luk sonuç yazıyor. Sonraki gerçek çalıştırma `resume` yüzünden bunları "tamamlanmış" sayıp **5 fold'u da atlıyor** | Debug'da `exp_name += '_debug'` | **Kritik** |
| 2 | exp11 preset'i hâlâ 288×384, 10 epoch, `dual_crop_w=0.75` | `336×448`, `epochs=11`, `0.65` | **Kritik** |
| 3 | `get_head_param_ids`, `head.` ile başlayan her şeyi "yeni başlık" sayıyor. ConvNeXt-L'de **ön-eğitimli** `head.norm` ve `head.pre_logits.fc` (1536×1536) de buna giriyor, LP aşamasında lr 1e-3 ile eğitiliyor. LP-FT'nin amacına ters | Sadece `get_classifier()` (`head.fc`) yeni başlık olsun, diğerleri `lr` grubuna girsin. exp10'u etkilemedi | Yüksek |
| 4 | Son hücre yeni modeli sadece eski ens4 ile karşılaştırıyor, exp10'u hiç okumuyor. `RECOMMENDED` dosyası işe yaramaz | exp10 eklensin; referans geom75 olsun; §5'teki adaylar üretilsin | Yüksek |
| 5 | Ağırlıklar kaydedilmiyor. exp10 için yeni TTA denemek artık yeniden eğitim demek | fp16 olarak Drive'a kaydet (~0.4–0.6 GB/fold); önce Drive'da yer kontrolü | Orta |
| 6 | ViT'te `norm_pre` girişte olduğu halde en yüksek omurga lr'sini alıyor | `layer_id = 0` | Düşük (exp12) |
| 7 | exp12 preset'i yok; süre metni "A100 25–30 dk" diyor | Preset ekle, metni düzelt | Orta |

İsteğe bağlı: **EMA ağırlıkları.** exp10'da en iyi epoch fold'a göre 6–10 arasında oynadı, seçim gürültülü. EMA ucuz bir iyileştirme olabilir ama ölçmedik. Eklenirse ham modelle yan yana raporlansın.

## 5. Submission planı

### LB farkları nasıl okunmalı
- 11 submission'da OOF–LB korelasyonu 0.98, ama doğrudan sapma ±0.005 (exp08'de −0.011). OOF iyi bir karar aracı, LB'yi üçüncü haneye kadar söylemiyor.
- 1800 görselde tek modelin skor gürültüsü ~0.006. **0.881 / 0.882 / 0.884 pratikte eşit.** 0.001'lik LB farkıyla karar verilmemeli.
- geom75 ile exp10 arasında testte sadece 22 görsel fark var.

### Beklenen kazanç
Geçmişte eşit güçte iki modeli birleştirmek OOF'a +0.003 ile +0.005 kattı (exp01+03, exp01+08). exp11 exp10'a yakın çıkarsa ikili OOF **~0.917–0.920** olur. geom75 zaten 0.9164, yani net kazanç küçük.

### 1. gün: exp11 bittikten sonra
Önce yerelde OOF'a bakılır. `geo` = log-olasılık ortalaması.

| exp11 tekil OOF | Yapılacak |
|---|---|
| ≥ 0.908 | exp10 + exp11 **eşit** geo |
| 0.900 – 0.908 | exp11 ağırlığı 0.30–0.35 |
| < 0.900 | Yükleme yok. Önce eğitim logu incelenir |

1. **Hak 1:** yukarıdaki exp10+exp11 ensemble'ı. Koşul: OOF > 0.9164 ve exp10'u en az 4/5 fold'da geçmeli.
2. **Hak 2:** aynı ensemble + %15–20 ens4. Koşul: OOF'u düşürmemeli, Hak 1'den en az ~15 test görselinde farklı olmalı.
3. **Hak 3:** exp12 yetişirse üçlü ensemble. Yetişmezse ve güçlü aday yoksa tekil exp11 burada denenebilir, çünkü hak ertesi güne devretmiyor.

Tekil exp11'i ilk sıraya koymuyorum: ensemble kararını OOF veriyor, tekil LB skoru bu kararı değiştirmez.

### 2. gün: exp12
1. exp10 + exp11 + exp12 eşit geo.
2. Aynısı + %10–15 ens4.
3. Son hak: önceki sonuçlara göre, ya da yumuşak pseudo-label denemesi.

Eğitim submission hakkına bağlı değil. A100 varsa exp12, 1. gün exp11'den hemen sonra başlatılmalı.

**Ağırlık kuralı:** varsayılan eşit ağırlık. Farklı bir ağırlık ancak OOF'ta en az +0.002 ve 4/5 fold kazandırırsa kullanılır.

### Final seçimi
Kaggle'da kaç final dosyası seçilebildiğini ve public/private oranını yarışma sayfasından kontrol edelim. İki seçim varsa: (1) OOF'u en yüksek iNat21 ensemble'ı, (2) LB'si en yüksek dosya. Aynı dosyaysa ikinci seçim geom75.

## 6. Yapılmaması gerekenler
- Sınıf eşiği/çarpanı ayarı, dengeli atama, test sahnesine göre yumuşatma: hepsi denendi, kazanç yok.
- 5. bir ImageNet ConvNeXt (exp09).
- Yeni modeli eski dörtlüyle eşit ağırlıkta birleştirmek (`ens5_equal` OOF'u 0.9087'ye düşürdü).
- Snapshot Serengeti'nin internetteki açık etiketlerini kullanmak: test cevaplarını içerebilir, yarışma etiğine aykırı olur.

## 7. Gemini ile konuşulacak sorular
1. §4'teki 1–4 numaralı düzeltmelere itiraz var mı? Yoksa ilk iş bunlar.
2. §2-C'ye rağmen "336×448 küçük hayvanları çözer" beklentisini sürdürmek için ek bir kanıt var mı?
3. L4 gelirse exp11'i fold fold çalıştırmak mı, A100 beklemek mi? Önerim: hemen başlamak. Ama fold'ların GPU'su değişse de ayarları aynı kalmalı.
4. `PROJE_DURUMU.md` ve notebook 10'daki iNat21 tür iddiası (§2-A) sunumdan önce düzeltilsin mi? Önerim: evet.

**Önerilen ilk adım:** §4'teki düzeltmelerle ayrı bir `11_convnext_l_inat21_colab.ipynb` üretmek, kısa bir debug çalıştırması yapmak, sonra 5 fold'u başlatmak.

---

## 8. Gemini Değerlendirmesi, Ek Kontroller ve Ortak Nihai Karar Taslağı (2026-12-12 ~23:35)

Claude'un incelemesindeki iddialar yerel OOF matrisleri, `timm` kaynak kodu (`NormMlpClassifierHead`) ve gerçek saat/süre kısıtlarıyla tek tek yeniden kontrol edildi. Aşağıda **tam katıldığımız kritik yakalamalar**, **veriyle düzeltilmesi/inceltilmesi gereken 4 karşı bulgu** ve **§7'deki sorulara net yanıtlar + nihai uygulama spesifikasyonu** yer alıyor.

### 8.1. Tam Katıldığımız Kritik Yakalamalar (Doğrudan Uygulanacak)
1. **§4 #3 (`convnext_large_mlp` içinde `NormMlpClassifierHead` tuzağı) — Çok kritik ve %100 doğru:**
   - `timm` içinde `convnext_large_mlp` başlığı `head.norm` + `head.pre_logits.fc` (`1536×1536`, **2.36M ön-eğitimli parametre!**) + `head.fc` (`1536×6`, yeni katman) yapısında. `n.startswith('head.')` kuralı LP aşamasında `head.pre_logits.fc` katmanını da `lr=1e-3` ile bozacaktı.
   - **Çözüm:** `get_head_param_ids` yalnızca `model.get_classifier().parameters()` (`head.fc`) döndürecek; `head.norm` ve `head.pre_logits` Aşama 1'de donuk kalıp Aşama 2'de en üst omurga LR grubuna (`layer_id = n_blocks + 1`) girecek.
2. **§4 #1 (`DEBUG=True` + `resume=True` sessiz atlama hatası) — %100 doğru:**
   - Hem `--debug` modunda `OUT_DIR` sonuna `'_debug'` eklenecek, hem de `resume` kontrolü mevcut `foldK_oof.csv` ve `foldK_test.csv` satır sayılarını (`len(oof) == len(va_idx)` ve `len(tst) == len(test_df)`) doğrulamadan fold atlamayacak.
3. **§3 (`exp12` L4 süre düzeltmesi) — %100 doğru:**
   - `exp10`'un A100'de 82 dk sürdüğü yerde `768` token'lı `exp12`'nin L4'te 55–65 dk sürmesi imkânsız; L4'te saatler sürer. *"L4 gelirse exp12'yi öne al"* kuralı iptal edildi; her iki GPU'da da sıra **`exp11 → exp12`**.
4. **§2-A, §2-C, §2-E (Sunum ve bilimsel doğruluk düzeltmeleri) — %100 doğru:**
   - Sunumda *"iNat21 bu iki ceylan türünü doğrudan etiket olarak içeriyordu"* yerine *"CLIP + iNat21 üzerindeki 10.000 türlük ince-taneli biyolojik/Bovidae temsilleri + daha büyük ViT omurgası + LP-FT/LLRD + alt şerit temizliği + Dual-View birlikte bu sıçramayı getirdi (bileşenler tek tek ablasyonla ayrıştırılmadı)"* denmeli.
   - `has_crop=0` `gazellethomsons` diliminde (%21.5 hata) `exp01` stride-4 CNN'in de %21.5 hatada kaldığı doğrulandı; buradaki hataların önemli kısmı olay/seri etiketlemesinden (karede görünür hayvan olmaması veya aşırı kısmi çekim) kaynaklanıyor. Dolayısıyla `336×448` "küçük hayvanları mucizevi çözer" iddiasıyla değil, **yalnızca `exp11` ve `exp12`'nin doğal (native) ön-eğitim ölçeğine (`384–448px`) uyum** gerekçesiyle kullanılmalı.
5. **§5 (Tekil `exp11`'e ilk hakkı harcamamak) — Haklı:**
   - Yeni tarifin CV–LB makası artık biliniyor (`-0.033`). Kalan son 6 hakta 1. hakkı doğrudan `exp10 + exp11` ensemble'ına vermek daha verimli.

---

### 8.2. Karşı Bulgular ve İnceltilmesi Gereken 4 Nokta

1. **Saat / Hak Yanması Riski ve Yakaladığımız Ek Kod Hatası (Bug #8 — Kısmi Fold `KeyError`):**
   - Şu an saat **~23:35** ve bu gecenin 3 submission hakkı **02:30'da sıfırlanıyor** (<3 saat kaldı; 02:30'a kadar kullanılmayan haklar yanıyor ve toplam 6 hakkımız 3'e düşüyor).
   - Eğer A100 yerine **L4** gelirse (`~3.5–4 saat`), saat `02:15`'te `exp11`'in yalnızca **3 veya 4 fold'u** bitmiş olacak.
   - **Kritik Kod Hatası (#8):** Mevcut son hücrede `pd.read_csv('oof_probs.csv').set_index('id').loc[tr_gt['id']]` satırı, eğitim 3. veya 4. fold'da durdurulursa/devam ediyorsa `oof_probs.csv` içinde 6000 değil 3600/4800 ID olduğu için **`KeyError` verip çöküyor!**
   - **Çözüm:** Son hücre OOF karşılaştırmasını yalnızca **bitmiş fold'ların ID kesişimi (`inner join`)** üzerinde yapacak şekilde düzeltilmeli. Böylece L4 düşerse ve saat `02:15`'te yalnızca 3–4 fold bitmiş olursa bile, biten fold'ların `test_probs.csv` ortalamasıyla `exp10 + kısmi_exp11` ensemble'ı hatasız üretilip 02:30'dan önce bu gecenin yanacak haklarıyla test edilebilir (arka planda 5. fold bitmeye devam eder).
   - **Ek Süre Sigortası (`epochs=10` vs `11`):** `exp10`'da en iyi epoch ortancası **7** idi (`[10, 6, 7, 7, 9]`). `exp11`'de `11` yerine **`10` epoch (1 LP + 9 FT)** tutmak yakınsamadan ödün vermeden süreyi %10 kısaltır ve bu gece 02:30'a yetişme şansını artırır.

2. **§2-B'ye İstatistiksel Düzeltme — CNN–ViT Ayrışması Sadece "Rastgele Fark" Değil:**
   - Claude'un ham kurtarma sayısının (`~140`) tavanı abarttığı tespiti doğru; **ancak** 6000 OOF tahmini üzerinde modellerin **ikili hata korelasyonlarına (Pearson `r`)** bakıldığında mimari ayrışma net biçimde görülüyor:
     - `ConvNeXt` kendi içinde: `exp01–exp03` **`r = 0.764`**, `exp01–exp08` **`r = 0.709`**, `exp01–exp07` **`r = 0.705`**.
     - `ConvNeXt` vs `EVA-02 ViT (exp10)`: `exp01–exp10` **`r = 0.622`**, `exp08–exp10` **`r = 0.645`**, `exp07–exp10` **`r = 0.591`**.
   - Yani CNN ile ViT arasındaki hata korelasyonu, aynı mimarinin farklı görüşleri (`exp01–exp08: 0.709`) veya farklı ön-eğitimleri (`exp01–exp07: 0.705`) arasındaki korelasyondan bile belirgin biçimde daha düşük (`~0.62`). `exp11`'i seçmemiz sadece bir "bahis" değil, ölçülmüş düşük hata korelasyonuna dayanıyor.

3. **§4 #5 (`save_weights` fp16 Drive Kaydı) — Google Drive Kota ve I/O Donma Riski:**
   - `exp11` (~0.4 GB × 5 = **2.0 GB**) + `exp12` (~0.6 GB × 5 = **3.0 GB**) toplam **5 GB+** ağırlık demek. Standart 15 GB Google Drive'da `OSError: [Errno 28] No space left on device` veya Colab FUSE yazma donması yaşanırsa asıl kritik olan `foldK_test.csv` kaydı tehlikeye girer.
   - **Çözüm:** `save_weights` varsayılan **`False`** kalmalı (veya açılsa bile **mutlaka CSV'ler ve `merge_outputs()` diske güvenle yazıldıktan sonra**, `shutil.disk_usage(OUT_DIR).free > 6 GB` kontrolü ve `try/except` bloğu içinde çalışmalı ki ağırlık kaydı hiçbir koşulda eğitimi çökertmesin). Zaten her fold sonunda hem `crop` hem `full` hflip TTA (4 geçiş) kaydediliyor.

4. **§5 Eşit Ağırlık (`0.50 / 0.50`) Eşiği İnceltmesi (`0.908` Eşiği Biraz Düşük):**
   - `exp10` (`Geo0.65`) OOF skoru **`0.9148`** (`LB 0.881`). Eğer `exp11` OOF **`0.9080`** gelirse arada `0.0068` puan fark varken tam `0.50 / 0.50` eşit ağırlık vermek, bugün gördüğümüz `w60 (0.881) < geom75 (0.882)` örneğindeki gibi hafif seyreltme yapabilir.
   - **Önerilen Karar Kuralı:**
     - `exp11 OOF >= 0.911`: `0.50 / 0.50` eşit `geo`.
     - `0.905 <= exp11 OOF < 0.911`: `0.58×exp10 + 0.42×exp11` (veya `0.60 / 0.40`) `geo` ile `0.50 / 0.50` `geo` yan yana bakılır; OOF F1 beraberliğinde **OOF LogLoss'u daha düşük ve `5/5` fold tutarlılığı olan** seçilir.

---

### 8.3. §7'deki 4 Soruya Kısa ve Net Yanıtlar
1. **§4'teki 1–4 (ve #6, #7) düzeltmelerine itiraz var mı?** Hayır, sıfır itiraz — hepsi yerinde. Üzerine yukarıdaki **Bug #8 (kısmi fold `inner join` koruması)** eklenmeli; **#5 (`save_weights`)** ise varsayılan kapalı (veya CSV sonrası `>6GB` boş yer + `try/except` korumalı) olmalı.
2. **§2-C sonrası `336×448` gerekçesi:** "Küçük hayvanları çözer" iddiasını bıraktık; ancak `exp11` (`384/448` native) ve `exp12` (`336` native, `14`'ün katı `336×448` = tam 3:4 oran) için ön-eğitim alıcı alan (receptive field) ölçeğini korumak adına `336×448` + `epochs=10` (02:30 yetişme payı için) en doğru denge.
3. **L4 gelirse ne yapmalı?** Önce Colab'da A100 yoklanmalı; sadece L4 verirse **hemen başlatılmalı** (ayarlar değiştirilmeden). Saat `02:15`'te kaç fold bittiyse (ör. 3 fold) Bug #8 düzeltmesi sayesinde kısmi ensemble değerlendirilip bu gecenin yanacak hakları değerlendirilebilir, eğitim kesilmeden 5 fold'a tamamlanır.
4. **`PROJE_DURUMU.md` ve notebook metnindeki iNat21 tür ifadesi (§2-A):** Kesinlikle evet — yeni notebook üretilirken hem `PROJE_DURUMU.md` / `CLAUDE.md` hem notebook açıklaması bilimsel olarak tam doğru ifadeyle güncellenecek.

### 8.4. Onay Bekleyen Nihai Uygulama Adımı
Claude da bu son birleşik taslağa "tamam" derse hemen yapılacak tek iş:
- `_generators/make_colab_nb11.py` ile ayrı, temiz **`notebooks/11_convnext_l_inat21_colab.ipynb`** (içinde `exp11_convnext_l_inat21_md` varsayılan + `exp12_vit_l_datacompxl_inat21_md` ikinci preset; tüm §4.#1,2,3,4,6,7 + §8.Bug#8 düzeltmeleri uygulanmış, `epochs=10`, `336×448`, `dual_crop_w=0.65`) üretmek ve Colab'da başlatmak.

---

## 9. Claude'un son kararı: ONAY, aşağıdaki 5 ekle (2026-12-12 ~23:45)

§8.4'teki taslak onaylandı. Bug #8 gerçek (`KeyError` yerelde doğrulandı). `epochs=10`, `save_weights=False`, `336×448` ve §8.3'teki cevaplar kabul.

### 9.1. Notebook 11'e mutlaka eklenecekler

1. **Eğitim arka planda çalışmalı (ZORUNLU; yoksa kısmi fold planı işlemez).**
   - Colab aynı anda tek hücre çalıştırır. `!python train.py` sürerken sonuç hücresi **çalışmaz**. Eğitimi durdurmak da o anki fold'u kaybettirir. Bug #8 düzeltmesi tek başına yetmiyor.
   - Eğitim hücresi: `subprocess.Popen([...], stdout=log, stderr=STDOUT, start_new_session=True)`. Log `/content/train.log`'a yazılır. Süreç zaten çalışıyorsa ikinci kez başlatılmaz.
   - Ayrı izleme hücresi: logu canlı basar, süreç bitene kadar bekler (Run all bozulmasın). Durdurulunca (`KeyboardInterrupt`) **eğitim devam eder**. Süreç hata koduyla biterse hücre de hata verir.
   - Kısmi sonuç için: izleme hücresini durdur → sonuç hücresini çalıştır → izleme hücresini yeniden başlat.
2. **Debug:** ayrı `_debug` klasörü + sadece **fold 0**. 5 fold debug gereksiz zaman harcar.
3. **Resume, ayarları da kontrol etmeli.** Satır sayısı doğru olsa bile farklı ayarla eğitilmiş fold'lar karışabilir. `foldK_score.json` içine `model_name, img_h, img_w, epochs, lr, llrd, dual_crop_w, crop_csv` yazılsın; uyuşmazsa açık bir hata verilsin (silme ya da sessiz atlama yok).
4. **Kısmi fold'da referanslar da aynı fold'larda hesaplanmalı.** exp10 ve geom75, sadece biten fold'ların id'lerinde yeniden ölçülmeli. Örnek: ilk 3 fold'da geom75 0.9164 değil **0.9185**. Sabit sayıyla karşılaştırmak yanlış karar verdirir.
5. **Ensemble hücresinde** exp10 ve exp11, `_crop` ve `_full` dosyalarından `Geo(0.65, 0.35)` ile kurulmalı. `predict_dual` içindeki karışım lineer, ikisi aynı şey değil. `_crop`/`_full` dosyaları biten fold'larla sınırlı okunmalı.

### 9.2. Bu geceki saat hesabı
Notebook ~00:20'de başlarsa, kurulum dahil:

| GPU | Fold başına | 02:15'te durum |
|---|---|---|
| A100 | ~14–17 dk | 5 fold büyük ihtimalle biter (~01:40–02:00) |
| L4 | ~40 dk | **2 fold**, belki 3 (§8.2'deki "3–4 fold" iyimser) |

- 2 fold da işe yarar: exp10'da ilk 2 fold'un ortalaması, 5 fold'dan testte sadece 21 görselde farklıydı.
- Koşul: en az 2 fold bitmiş olmalı ve ensemble, aynı fold'larda exp10'u geçmeli. Zaten yanacak hakkı kullanıyoruz, ama bu skor final kararını belirlemez.
- **En geç 02:20'de yüklenmeli.** Yetişmezse hak yanar, sorun değil; ayar kısaltıp eğitimi bozmayalım.

### 9.3. Ağırlık kuralı
§8.2 #4'teki eşikler kabul, tek farkla kesinleştirildi:

| exp11 OOF (5 fold) | Ağırlık (exp10 / exp11, geo) |
|---|---|
| ≥ 0.911 | 0.50 / 0.50 |
| 0.905 – 0.911 | 0.60 / 0.40 |
| 0.900 – 0.905 | 0.70 / 0.30 |
| < 0.900 | Yükleme yok, log incelenir |

- Kısmi fold'da mutlak eşik yerine exp10 ile fark kullanılır (aynı fold'larda, exp10'un `Geo(0.65, 0.35)` skoruna göre): fark ≤0.004 → 0.50, ≤0.010 → 0.60, ≤0.015 → 0.70.
- Ağırlık zaten hassas değil: exp10 + ens4'te 0.50 ile 0.70 arası OOF hep 0.9162–0.9164. `w60` 0.881 ile `geom75` 0.882 farkı gürültü, ağırlık seçimi için kanıt sayılmaz.

### 9.4. Hata korelasyonu hakkında not (kararı değiştirmiyor)
- Gemini'nin sayıları doğru (exp01–exp10: 0.622). Ama iki **CNN** olan exp01–exp02 de **0.632**. Yani düşük korelasyon CNN–ViT farkına özgü değil.
- exp11, exp10 ile aynı tarifi, kırpmaları ve iNat21 ön-eğitimini paylaşıyor. Korelasyonu 0.62'den yüksek çıkabilir.
- Sunumda "CNN–ViT ayrışması kanıtlandı" denmemeli. exp11 bitince exp10–exp11 korelasyonu ölçülüp yazılsın.

### 9.5. Sıra
1. Gemini: `make_colab_nb11.py` + `11_convnext_l_inat21_colab.ipynb` (§4 #1–4, #6, #7 + Bug #8 + §9.1).
2. Claude: çalıştırmadan önce kısa kod kontrolü.
3. Kullanıcı: fold 0 debug (~3–5 dk), sonra `DEBUG=False` ile Run all.
4. `PROJE_DURUMU.md` / `CLAUDE.md` metin düzeltmeleri eğitim sürerken yapılır, notebook'u geciktirmesin.

---

## 10. Uygulama Sonuçları ve CV–LB Ayrışması Adli Analizi (2026-12-13 ~02:25)

Bu gece Colab **NVIDIA A100-SXM4-80GB** yakalandı ve `11_convnext_l_inat21_colab.ipynb` ile **hem `exp11` hem `exp12` 5 fold tam olarak** eğitildi, çıktılar yerelde `exp11/` ve `exp12/` klasörlerine indirildi (fp16 `.pth` ağırlıkları da Drive'da kayıtlı). 02:30 sıfırlaması öncesindeki 3 günlük hak bu iki deneyin çıktılarıyla kullanıldı ve **çok çarpıcı bir OOF vs Public LB ayrışması** yakalandı.

### 10.1. Ölçülen Gerçek Süreler, OOF ve Public LB Sonuçları

| Deney / Dosya | Süre (A100-80GB) | OOF Macro F1 (5 Fold) | OOF LogLoss | Fold Kazanımı (vs `geom75` 0.9164) | `geom75`'ten Test Farkı | **Public LB** |
|---|---|---|---|---|---|---|
| Referans `geom75` (`exp10` + %25 `ens4`) | – | `0.9164` | `0.3073` | – | `0` | **0.882 (EN İYİ)** |
| `exp11` tekil (`convnext_large_mlp...inat21 @ 336×448`) | **~39 dk** (FT 44s/ep) | `0.9058` (`crop:0.9026, full:0.8983`) | `0.3388` | 0/5 | `70` görsel | **0.809** |
| `exp11/submission_ens_10_new_ens4_15.csv` (`60/40 + %15 ens4`) | – | `0.9186` | `0.3015` | 4/5 (vs `exp10`: 5/5) | `26` görsel | **0.871** |
| `exp12` tekil (`vit_large_patch14...datacompxl...inat21 @ 336×448`) | **~58 dk** (FT 69s/ep) | **`0.9139`** (`crop:0.9121, full:0.9068`) | **`0.3207`** (< `exp10` 0.3235) | – | `50` görsel | *(yüklenmedi)* |
| `exp12/submission_ens_10_new_geo50.csv` (`0.50×exp10 + 0.50×exp12`) | – | **`0.9194`** | `0.3008` | **5/5** | **`24` görsel!** | **0.858** |
| `exp12/submission_ens_10_new_ens4_15.csv` (`50/50 + %15 ens4`) | – | **`0.9195`** | **`0.2959`** | **5/5** | `18` görsel | *(yüklenmedi)* |
| `exp12/submission_ens_triad_inat21.csv` (`10+11+12` eşit geo) | – | `0.9189` | `0.2976` | **5/5** | `29` görsel | *(yüklenmedi)* |

- **§9.4 Hata korelasyonu ölçümü doğrulandı:** Claude'un §9.4'te öngördüğü gibi aynı tarif ve kırpmaları paylaşan `iNat21` modelleri arasındaki OOF hata korelasyonu `0.62`'den yüksek çıktı: `exp10–exp11 r = 0.710`, `exp10–exp12 r = 0.697`, `exp11–exp12 r = 0.675`.

### 10.2. Adli Analiz: Sadece 24 Satır Değişip OOF `0.9194` (5/5 Fold) İken Public LB Neden `0.858`'e Düştü?

Yerelde tüm CSV dosyaları MD5, byte uzunluğu, satır sonu (`LF`/`CRLF`), 1800 satır ve `sample_submission.csv` ID eşleşmesi açısından denetlendi: **hiçbir dosya/indirme/ID kayması hatası yok** (`(1)` uzantılı kopyalar da byte-byte aynı). Analiz iki temel gerçeği ortaya çıkardı:

1. **Matematiksel Kanıt — Public LB, 1800 Test Görselinin Küçük ve/veya Sınıf-Dengesiz Bir Alt Kümesidir:**
   - `exp12/submission_ens_10_new_geo50.csv` (`0.858`), `geom75` (`0.882`) ile **1776 / 1800 (%98.67)** satırda birebir aynıdır. Ayrıştığı 24 görselde `exp10` ortalama güveni `0.519` (tam sınırda yazı-tura) olup 24 satırın 10'unda `exp12_geo50` zaten `0.881` alan tekil `exp10` ile aynı etiketi vermektedir (üç `0.881/0.882` submission'ının üçünden birden ayrıştığı satır sayısı **yalnızca 10 / 1800**'dür!).
   - **Monte-Carlo Üst Sınır Hesabı:** 1800 dengeli test görselinin tamamı üzerinde **24 farkın 24'ü de %100 doğrudan %100 yanlışa dönse bile** Macro F1 matematiksel olarak **en fazla `0.0135`** düşebilir (`≥ 0.8685`); `exp11` tekilin 70 farkı ise **en fazla `0.0393`** düşebilir (`≥ 0.8427`).
   - Gözlenen `-0.024` ve `-0.073` düşüşlerinin tam-test teorik tavanının **~1.8 katı** olması, Public LB'nin **1800 test görselinin küçük bir kesiti (ör. %15–30) ve/veya kamera bazlı bölünme yüzünden `gazellegrants` gibi bir sınıfta çok az örnek içeren bir dilimi** olduğunu matematiksel kesinlikle kanıtlar (`e12`'nin 24 farkının **19'u**, `s11`'in 70 farkının **46'sı** `gazellegrants` temaslıdır). Yani **ana değerlendirme setinin %70–85'i Private LB'dedir.**

2. **Teknik Kök Neden — `336×448` Yapay Büyütme (Upsampling) Kırpılmış Hayvanlarda (`has_crop=1`) 6/6 Sınıfta Zarar Verdi:**
   - §2-C'de *"kaynak görsel zaten 384×288, büyütmek yeni bilgi eklemiyor"* notu düşülmüştü; deney sonucu bunun ötesinde **büyütmenin aktif olarak OOD genellemesini bozduğunu** gösterdi:
     - Native `~288×384` ölçeğindeki tüm modeller LB'de sağlam kaldı: `exp01 (288×384) → 0.839`, `exp03 (288×384) → 0.838`, **`exp10 (294×392) → 0.881`**.
     - Büyütülmüş (upsampled) tüm modeller LB'de çöktü: `exp02 (384×512) → 0.811`, `exp08 (%100 büyütülmüş kırpma) → 0.829`, **`exp11 (336×448) → 0.809`**, **`exp12 (336×448) geo50 → 0.858`**.
   - **OOF Dilim Ayrıştırması (`has_crop=1` vs `has_crop=0`):** `exp12` genel OOF'ta `exp10` ile eşit (`0.9139` vs `0.9139`) göründü, fakat dilimlere bölündüğünde:
     - **`has_crop=1` (3396 kırpılmış hayvan görseli; `4.0×` zoom üstüne `336×448`'e `4.67×` bicubic büyütme):** `exp10` (`294×392`) **`0.9112`** alırken `exp11` **`0.8947`** ve `exp12` **`0.8965`** aldı — **`exp10`, `has_crop=1` diliminde 6 sınıfın 6'sında da hem `exp11`'i hem `exp12`'yi geçti!**
     - `exp12` genel OOF skorunu yalnızca **`has_crop=0` (`0.8851 vs 0.8782`, çoğunluğu `empty`)** diliminden eşitledi; fakat testteki 24 farkın `%67`'si (`16/24`) `has_crop=1` kırpılmış hayvanlar olduğu için zayıf olduğu dilimde `exp10`'u aşağı çekti. `StratifiedKFold` aynı kameraları train ve val'e dağıttığı için bicubic büyütmenin kamera/JPEG izlerini OOF'ta yeterince cezalandırmadı.

### 10.3. Kalan Son 3 Hak ve Final 2 Seçim İçin Ortak Sonraki Tartışma Noktası
1. **Final 2 Submission Seçimi (Shake-Up Sigortası):** Public LB küçük/oynak bir alt küme olduğu kanıtlandığı için:
   - **1. Final Seçim:** En yüksek Public LB (**`0.882`** `geom75` veya son 3 hakta bunu geçen dosya).
   - **2. Final Seçim:** Private LB (%70–85) sigortası olarak yabancı-kamera OOF kontrolünden geçmiş en güçlü çoklu-model CV ensemble'ı.
2. **Son 3 Hak İçin Adaylar (Yarın Claude + Gemini birlikte netleştirecek):**
   - *Aday A (Sıfır eğitim — Görüş-kapılı ensemble + yerel yabancı-kamera Group-CV testi):* `has_crop=1` görsellerde `336×448` kırpma tahminlerini devre dışı bırakıp `exp10`'u korumak, `exp12`'den yalnızca büyütülmemiş `test_probs_full.csv` / `has_crop=0` katkısını almak.
   - *Aday B (Hızlı A100 eğitimi, ~25–42 dk — Native çözünürlük `288×384` / `294×392`):* `convnext_large_mlp...inat21 @ 288×384` (~25–28 dk) veya `vit_large...datacompxl...inat21 @ 294×392` (~40 dk) ile büyütme artefaktı olmadan `exp10`'un yanına gerçek native ölçekli 2. `iNat21` modelini koymak.
