# 7. Nihai model

> Taslak (4 Aralık 2026). Bu bölüm `docs/spec.md` içindeki "Exploratory search E" ve "Final model" kayıtlarından ve `docs/model_card.md`'den yazıldı. Bütün sayılar `outputs/tables/` altındaki tablolardan alındı.

## 7.1 Nereden başladık

Faz 1 ve Faz 2'de önceden ilan edilen hiçbir model, eşikleri ayarlanmış VHI'yı geçemedi. Ölçüt, 11 eğitim yılı üzerinde yıl dışarıda bırakmalı çapraz doğrulamada (ÇD) makro F1'di; ayarlı VHI'nın puanı 0,302'dir.

| Aday | ÇD makro F1 |
|---|---|
| XGBoost (v2, en iyisi) | 0,29 |
| Random Forest | 0,28 |
| D1 piksel GRU | 0,257 |
| D2 hücre GRU | 0,256 |
| D3 90 m yama CNN | 0,282 |

Bu yüzden 2021–22 test yılları bu modellerin hiçbiri için puanlanmadı. Kullanıcının 3 Aralık'taki isteği üzerine **keşif amaçlı bir arama** (E) yapıldı. Amaç, VHI'yı geçen bir yapılandırma bulmak ve onu son bir kez test yıllarında sınamaktı.

## 7.2 Arama nasıl yapıldı

**Ortak kurallar:**
- Girdiler yalnızca uydu verisidir (`features.csv.gz`): VHI, VCI, TCI, NDVI z ve LST z. Bunlar hem hücre ortalaması hem il ortalaması olarak, t, t−1 ve t−2 aylarında kullanıldı.
- Yağış, sıcaklık yeniden analizi, toprak nemi ve SPEI girdi olarak kullanılmadı.
- Etiket, hücre-ay SPEI-3 sınıfıdır.
- Satırlar, VHI kurallarıyla aynı 33.642 eğitim hücre-ayıdır.

**İç içe çapraz doğrulama:**
- Her dış yıl için yapılandırma, kalan 10 yıl üzerindeki iç ÇD ile seçildi; seçilen yapılandırma dış yılda puanlandı.
- Sınıf eşikleri, katman dışı (out-of-fold) tahminler üzerinde makro F1 için ayarlandı.
- Her turun yapılandırma listesi, çalışmadan önce `spec.md`'ye yazılıp commit edildi.

| Tur | Yapılandırmalar | İç içe makro F1 | VHI'dan iyi olduğu katman |
|---|---|---|---|
| 1 | 9 VHI skor kuralı + 5 model | 0,372 | 7/11 |
| 2 | 8 ay değişkensiz sırt (ridge) varyantı | 0,392 | 8/11 |
| 3 | 9 yapılandırma: lojistik, hücre anomalisi, komşuluk yumuşatma, uzun gecikmeler, iç ÇD ile α, karışımlar | 0,426 | 9/11 |

**Turların sınırları:**
- 2. ve 3. turlar, önceki turların sonuçları görüldükten sonra tasarlandı. Bu yüzden puanları iyimserdir.
- 3. turda hiçbir yeni yapılandırma, 2. turun R8 modelini geçemedi.
- Hücre anomalisi modelleri, lojistik regresyon, uzun gecikmeler ve iç ÇD ile α seçimi işe yaramadı.

## 7.3 Seçim ve dondurma

**Seçim kuralı** önceden ilan edildi: 31 yapılandırma içinde kendi yıl dışarıda bırakmalı makro F1'i en yüksek olan seçilir. Eşitlikte önce listelenen, yani daha basit olan kazanır. Kural **R8**'i seçti.

**R8 modeli:**
- Skor = 0,5 × il parçası + 0,5 × hücre parçası.
- **İl parçası:** il-ay ortalama SPEI-3'ünü tahmin eden bir sırt regresyonudur. Girdileri, 5 değişkenin il ortalamaları (t, t−1, t−2) ve önceki mevsimin ortalamalarıdır.
- **Hücre parçası:** hücrenin SPEI-3'ünü hücre ve il ortalamalarından tahmin eder.
- **Eşikler:** −1,060, −0,871 ve −0,547.

**Puanlar:**
- R8'in kendi ÇD puanı 0,423'tür. 31 yapılandırmanın en iyisi olduğu için iyimserdir.
- **Dürüst ÇD tahmini:** her dış yılda 31 yapılandırma arasından iç puana göre seçim yapan iç içe yöntem, makro F1 **0,392** (QWK 0,414) verdi. Bu, ayarlı VHI'dan 8/11 katmanda iyidir (VHI: 0,302, QWK 0,224).

**Dondurma:** model 11 eğitim yılının tamamıyla eğitildi. `outputs/models/final_model.joblib` ve `.json` dosyaları ile test satırlarının etiketsiz tahminleri, **test etiketlerine bakılmadan önce** commit edildi.

## 7.4 Test yılları: bir kez puanlandı

| Küme | Yöntem | Makro F1 [%95 GA] | QWK |
|---|---|---|---|
| Zamansal test (eğitim hücreleri × 2021–22) | **Nihai model** | **0,207** [0,055; 0,325] | 0,100 |
| | Ayarlı VHI | 0,215 | 0,001 |
| | Kogan VHI | 0,242 | 0,023 |
| Katı test (test hücreleri × 2021–22) | **Nihai model** | **0,197** [0,043; 0,322] | 0,112 |
| | Ayarlı VHI | 0,223 | 0,103 |
| | Kogan VHI | 0,274 | 0,132 |

**ÇD'deki kazanç test yıllarında doğrulanmadı.** Model makro F1'de her iki VHI kuralının biraz altında kaldı; QWK'si ise biraz daha yüksek. Güven aralıkları çok geniş, çünkü test yalnızca 14 yıl-aydan oluşuyor. Sonuç geldiği gibi yazıldı ve model sonradan değiştirilmedi.

**Aylara göre** (`final_test_months.csv`):
- **Haziran–Temmuz 2021:** şiddetli kuraklık doğru bulundu (doğruluk 0,99 ve 0,58).
- **Nisan–Mayıs 2021:** kaçırıldı; bitki örtüsü henüz tepki vermemişti.
- **Ağustos–Ekim 2021:** yağışlar dönmesine rağmen model kurak demeye devam etti.
- **Haziran–Ağustos 2022:** SPEI-3 yağışlı (+0,6 … +1,1) iken model kurak tahmin etti (doğruluk 0,00–0,14). Bu, V3'te gösterilen **taşınma (carry-over)** etkisidir: bitki örtüsü ve kök bölgesi toprak nemi 2021 kuraklığını hâlâ taşıyordu, 3 aylık SPEI ise taşımıyordu.

## 7.5 Ürün

`s28_final_model.py product` dondurulmuş modeli yükler ve yeniden eğitmez. 2014–2026 Nisan–Ekim dönemindeki her hücre-ay için tahmin üretir: 593 hücrede toplam 53.381 hücre-ay.

**Çıktılar:**
- `outputs/maps/model_YYYY_MM_class.tif`: 91 aylık sınıf haritası.
- `outputs/maps/model_season_YYYY_class.tif`: 13 mevsim haritası; her hücrede ayların en sık sınıfı alındı.
- Haritalar Cloud-Optimized GeoTIFF'tir, gömülü renk tablosu ve `.qml` stili taşır.
- `outputs/tables/final_model_predictions.csv.gz`: skor, sınıf ve bayraklar.

**Denetimler:** ürün, arama satırlarının ve test satırlarının tamamında dondurulmuş modelle birebir aynı sonucu veriyor.

**Web haritası:** "Model tahmini (deneysel)" katmanı ay ve mevsim olarak gösterilir. Hücre grafiğinin altında her ayın SPEI-3 sınıfı ve model sınıfı şerit olarak yan yana durur.

## 7.6 Sınırlar ve yorum

1. **Modelin becerisi il genelinde zamanlamadır.**
   - Tahmin edilen skorun il-ay ortalamaları arasındaki yayılımı SD 0,90'dır; bir ay içindeki hücreler arası yayılım ise SD 0,04'tür.
   - Hücrelerin ortalama %97'si o ayın en sık sınıfını alıyor.
   - Model fiilen bir il-ay sınıflandırıcısıdır, hücreler arası farkı göstermez. Bunun nedeni etikettir: 5 km'lik iklim endeksi ile 30 m'lik bitki örtüsü aynı ay içinde hücreler arasında uyuşmuyor (r ≈ 0,01).
2. **Taşınma:** kurak bir yılın ardından gelen yağışlı mevsim kurak görünür (2022).
3. **Sulama:** sulanan bahçe ve tarlalar meteorolojik kuraklıkta da yeşil kalır.
4. **Nisan 2025 zirai donu:** meyve ağaçlarındaki zarar VHI'yı düşürdü. Model 2025 mevsimini tamamen "şiddetli" olarak gösteriyor.
5. **`s02` sıcaklık yumuşatması:** modelin eğitildiği ve test edildiği etiketler, mekânsal olarak yumuşatılmış ERA5-Land sıcaklıklarından üretildi. Yerel sıcaklıklarla yeniden üretilen etiketler yalnızca duyarlılık denetiminde kullanıldı: SPEI-3 r = 0,995 ve sınıfların %92,1'i aynı. Nihai model yerel etiketlerle yeniden puanlanmadı.
6. **Kısa kayıt:** veri 13 mevsim, test ise 14 yıl-ay. Aynı 11 yıl üzerinde 31 yapılandırma denendiği için ÇD kazancının bir kısmı gürültü üzerinde seçimdir; bu payın büyüklüğü bilinmiyor.

**Sonuç:** projenin referans kuraklık sınıflaması Kogan eşikli VHI olarak kalıyor. Nihai model ÇD'de en iyi modeldir, ama test yıllarında VHI'yı geçmedi. Bu yüzden deneysel bir katman olarak sunuluyor. Asıl bulgu değişmedi: sınır modelde değil, etikette. Uydu verisi kuraklığın ne zaman olduğunu il genelinde yakalıyor, ama aynı ay içinde hücreler arasındaki SPEI-3 desenini yeniden üretmiyor.

## 7.7 Ek: Faz 3, iyileştirme denemeleri (4 Aralık 2026)

Nihai model test yıllarında doğrulanamayınca dört yol daha denendi. Her biri çalıştırılmadan önce `docs/spec.md`'de ("Phase 3") tanımlandı ve yalnızca bir kez çalıştırıldı.

**Landsat üzerinde, R8'i geçemeyen yollar:**
- İkili ("kuraklık var/yok") ve mevsimlik puanlama: ikili görevde R8 0,697, VHI 0,579; ancak R8 11 yılın yalnızca 6'sında daha iyi, kural karşılanmadı.
- Yalnızca kuru tarım ve mera pikselleri: 0,404–0,416 (R8 0,423).
- Önceki aylardan iklim girdileri (taşınma): 0,367.

**MODIS ile uzun kayıt (2001–2026), yeni ve hiç bakılmamış test yılları 2004 ve 2010:**
- **Uydu geçiş saati kayması.** Terra ve Aqua uydularının geçiş saatleri 2021'den sonra kayıyor; Terra 2026'da 104 dakika daha erken geçiyor. Bu kayma MODIS yüzey sıcaklığını bozuyor.
- **Birinci tur:** yalnızca bitki örtüsü (NDVI) girdileriyle kural karşılanmadı.
- **İkinci tur:** tam VHI, geçiş saatinin sabit olduğu yıllarda (2001–2021, 19 yıl) kullanıldı.
  - ÇD'de 0,362, MODIS VHI Kogan 0,293; kural karşılandı.
  - Dondurulan model **MB5**, 2004 + 2010'da bir kez puanlandı: zamansal test **0,398**, katı test **0,330**. En iyi referanslar 0,289 ve 0,291. Önceden yazılan okuma kuralına göre sonuç **doğrulandı**.
- **Sınırlar:** model şiddetli kuraklığı neredeyse hiç yakalamıyor (şiddetli sınıfın duyarlılığı ≈ 0). Kazancı normal ve hafif kurak ayları ayırmaktan geliyor. Güven aralıkları referanslarla örtüşüyor.
- **Termal kanalın payı:** aynı satır ve katlarda MODIS VHI, yalnızca bitki örtüsüne dayanan VCI'dan 0,046 daha iyi (19 yılın 15'inde).

**Karar (4 Aralık):** R8 nihai model olarak kalıyor. MB5 yalnızca belgelenmiş ek bir sonuçtur; harita ya da web katmanı üretilmeyecek.
