# 3. Örnek bir altlık: TKGM Parsel Sorgu

> Taslak (1 Aralık 2026). Sitede elle yapılan bir sorgudan ve TKGM'nin kullanım kılavuzu ile kullanım koşullarından yazıldı. Ekran görüntüleri ve indirilen örnek dosya yerelde tutuluyor (`docs/sources/parselsorgu/`), çünkü belirli bir özel parseli gösteriyorlar; raporun son hâline kişisel bilgi taşımayan biçimde eklenecek.

**Parsel Sorgu** (parselsorgu.tkgm.gov.tr), Tapu ve Kadastro Genel Müdürlüğü'nün kadastro parsellerini haritada gösteren web uygulamasıdır. Kılavuza göre 2014'ten beri herkese açıktır. Bir harita altlığından "hangi veriler elde edilebilir?" sorusuna somut bir örnektir: tek bir parsel için öznitelik bilgisi, sınır koordinatları, kenar uzunlukları, ortofoto ve beş farklı dosya biçiminde indirme sunar.

## 3.1 Parsele nasıl ulaşılır

Uygulamada dört sorgu yolu vardır (sol menü sekmeleri):

| Sekme | Nasıl çalışır |
|---|---|
| **İdari** | İl → ilçe → mahalle/köy → ada → parsel seçilir. Ada ve parsel numarası biliniyorsa en doğrudan yoldur. |
| **Adres** | Adres ile arama. |
| **Coğrafi** | Enlem ve boylam girilir (ör. 38,3225 – 38,4420). Harita o noktaya gider ve bir işaret koyar; parsel bilgisi için ardından parsele tıklanır. |
| **Analiz** | İl ve ilçe bazında yıllara göre taşınmaz istatistikleri (alım-satım yoğunluğu, ipotekli/ipoteksiz satışlar vb.). Parsel bilgisi değil, özet istatistik verir. |

Alt araç çubuğundaki **"Haritadan Sorgula" (i)** düğmesiyle haritada bir parsele tıklamak da aynı bilgi panelini açar. Arka plan altlığı **HGM Atlas**'tır (Harita Genel Müdürlüğü); yakın ölçekte ortofoto görüntüsü gösterilir.

## 3.2 Bir parselden ne elde edilir

Örnek olarak Malatya'nın **Arguvan** ilçesinde bir parsel sorgulandı (1 Aralık 2026). Bilgi panelinin **Öznitelik Bilgisi** sekmesindeki alanlar:

| Alan | Anlamı | Örnek parselde |
|---|---|---|
| İl, İlçe, Mahalle/Köy | İdari konum | Malatya, Arguvan, (köy adı) |
| Mahalle No | Mahallenin/köyün sayısal kodu | (sayı) |
| Ada, Parsel | Kadastro numarası | (ada/parsel) |
| Tapu Alanı | Tapuda kayıtlı alan (m²) | ≈ 9.000 m² |
| Nitelik | Tapudaki kullanım niteliği | *Kayısı Bahçesi ve Susuz Tarla* |
| Mevkii | Yöresel yer adı | boş |
| Zemin Tip | Taşınmazın türü | Ana Taşınmaz |
| Pafta | Kadastro paftasının numarası | (pafta no) |

Panelde **malik (sahip) adı yoktur**; kişisel bilgi gösterilmez. İkinci sekme **Bina/BB Listesi**, parseldeki binaları ve bağımsız bölümleri (daire, dükkân) listeler.

Panelin menüsü (⋮) şu bölümleri açar:

| Menü | Ne verir |
|---|---|
| Öznitelik Bilgisi | Yukarıdaki tablo |
| Panora Görünümü | Varsa sokak düzeyi panorama |
| Bağlı Detaylar | Parsele bağlı yapı, muhdesat (eklenti), irtifak hakkı gibi kayıtlar |
| **Koordinat Listesi** | Parsel köşelerinin enlem ve boylamı; **Kenar Uzunlukları** sekmesinde her kenarın metre cinsinden uzunluğu |
| Rota | Google, Bing veya Yandex ile yol tarifi |
| **İndirme** | Parseli dosya olarak indirme (3.3) |
| Ortofoto Bilgisi | Parsel için üretilmiş ortofotonun bilgisi |
| Paylaş | Bağlantı, e-posta veya sosyal medya ile paylaşma |

**Koordinat Listesi'nin hassasiyeti.** Örnek parselin 7 köşesi (8. nokta 1. noktaya döner) **coğrafi koordinatla, 4 ondalık basamağa yuvarlanmış** olarak gösterildi (ör. 38,9032 – 38,2524). 4 ondalık derece yaklaşık 10 m'dir; yani bu liste sınırı ancak ~10 m doğrulukla verir. Kenar uzunlukları ise santimetre düzeyinde yazılır (ör. 67,38 m). Hassas çalışma için ekrandaki liste değil, indirilen dosya kullanılmalıdır.

## 3.3 İndirme: beş biçim

İndirme menüsü tek bir parseli şu biçimlerde verir (Bölüm 4'teki formatlarla bağlantılı):

| Biçim | Türü | Ne işe yarar |
|---|---|---|
| **PDF** | Belge | Yazdırılabilir parsel çıktısı |
| **KML** | Vektör (Google Earth) | Google Earth'te açmak |
| **GeoJSON** | Vektör (web) | QGIS ve web haritaları |
| **SHAPE** (Shapefile) | Vektör (CBS) | QGIS, ArcGIS, NetCAD |
| **DXF** | CAD | AutoCAD, NetCAD |

Kılavuz (2017) dört biçim sayar; 2026'daki uygulamada PDF de eklenmiş. Dosya, tarayıcıda parselin zaten yüklenmiş geometrisinden üretilir; ayrı bir sunucu isteği yapılmaz.

**İndirilen örnek dosya (GeoJSON, 518 bayt):**

- **Koordinat sistemi: EPSG:4326 (WGS84 enlem/boylam).** Dosya bunu eski tarz bir `"crs"` alanıyla bildirir. Güncel GeoJSON standardı (RFC 7946) bu alanı kaldırmıştır; QGIS ve GDAL yine de doğru okur. Koordinat sırası boylam, enlemdir.
- **Hassasiyet: 5 ondalık basamak** (ör. 38,25236 – 38,90322), yani yaklaşık 1 m. Ekrandaki listeden (~10 m) on kat iyi, ama kadastro ölçüsünün kendisinden kaba.
- **Öznitelikler:** `Il`, `Ilce`, `Mahalle`, `Ada`, `ParselNo`, `Pafta`, `Nitelik`, `Mevkii`, `Alan`. Paneldeki *Mahalle No* ve *Zemin Tip* dosyada yoktur.
- **`Alan` sayı değil metindir:** `"9.003,03"` (Türkçe biçim: nokta binlik, virgül ondalık ayırıcı). Hesaplamada kullanmadan önce sayıya çevrilmelidir.
- **Kontrol:** dosyadaki geometriden UTM 37N'de hesaplanan alan 9.021,7 m², tapu alanı 9.003,03 m²; fark %0,2. Çevre 378,6 m, panelin kenar uzunluklarının toplamıyla (378,7 m) uyumlu.

Yani Parsel Sorgu'dan indirilen bir parsel, Bölüm 4'te anlatılan GeoJSON formatının tipik bir örneğidir: coğrafi koordinatlı tek bir poligon ve onun öznitelikleri. CBS'de alan ve uzunluk ölçmek için önce metrik bir projeksiyona (Malatya için UTM 37N, EPSG:32637) dönüştürülmelidir.

## 3.4 Kullanım koşulları ve ÇORAK için anlamı

TKGM'nin Parsel Sorgu kullanım koşullarından (v1.0) bu çalışmayı ilgilendiren maddeler:

- **Madde 3:** Web servislerine TKGM'nin izni olmadan doğrudan ya da dolaylı erişilemez. Yani **betikle (script) toplu veri çekmek ve eklentilerle servise bağlanmak yasaktır**; site yalnızca tarayıcıdan elle kullanılır.
- **Madde 4:** Sonuçlar **yalnızca bilgi amaçlıdır**; resmî işlemlerde kullanılamaz ve **ticari kullanım yasaktır**.
- Madde 5–12: Hatalardan sorumluluk kabul edilmez, hizmet değişebilir, Türk hukuku uygulanır.

Kullanım koşulları uygulamanın menüsünde ("Kullanım Koşulları") yer alır; 1 Aralık 2026'daki oturumda ayrıca bir onay penceresi çıkmadı.

**ÇORAK için sonuç:**

- Parsel Sorgu **tek tek parsel** için zengin bilgi verir: sınır, alan, tapudaki nitelik (ör. *kayısı bahçesi*, *susuz tarla*) ve indirilebilir geometri.
- Ancak madde 3 nedeniyle **il ölçeğinde toplu parsel verisi buradan elde edilemez**. ÇORAK'ın 12.000 km²'lik çalışma alanı için arazi örtüsü ESA WorldCover'dan (10 m, açık lisans) alındı; parsel düzeyi analiz bu projenin kapsamı dışındadır.
- Örnek parselin niteliği (*kayısı bahçesi ve susuz tarla*), ÇORAK'ın ilçe verim doğrulamasında kullandığı iki arazi türüyle (kuru tarım ve kayısı) birebir örtüşür. Tek bir parsel, uydu haritasındaki 30 m'lik bir pikselin arkasındaki gerçek arazi kullanımını göstermek için iyi bir örnektir.
