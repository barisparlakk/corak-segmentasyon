# 4. Dosya formatları ve uzantılar

> Taslak (29 Kasım 2026). Bölüm 5, burada anlatılan formatların ÇORAK'ta gerçekte hangi dosyalarda kullanıldığını diskteki dosyalardan gösterir.

Coğrafi veri iki temel modelde saklanır:

- **Vektör:** nokta, çizgi ve alan geometrileri ile bunlara bağlı öznitelik tablosu (ör. parsel sınırı ve ada/parsel numarası).
- **Raster:** düzenli bir hücre ağı; her hücrede bir değer bulunur (ör. 30 m'lik bir uydu görüntüsünde her pikselin yansıtım değeri).

Bunlara üç tür daha eklenir: zaman ve yükseklik boyutu taşıyan **çok boyutlu** veri, lazer taramadan gelen **nokta bulutu** ve teknik çizimden gelen **CAD** verisi. Bir harita altlığından "hangi verinin elde edileceği" sorusunun yarısı, verinin hangi formatta dağıtıldığıdır. Format; koordinat sistemini, öznitelikleri ve dosyanın hangi programla açılacağını belirler.

Her grup için tabloda üç şey verilir: dosyanın ne tuttuğu, hangi programla açıldığı ve ÇORAK'ta nerede karşımıza çıktığı.

## 4.1 Vektör formatları

| Uzantı | Ne tutar | Açan programlar | ÇORAK'ta |
|---|---|---|---|
| **Shapefile** (`.shp` + `.shx` + `.dbf` + `.prj`, isteğe bağlı `.cpg`) | Tek geometri türü ve öznitelik tablosu. `.shp` geometri, `.shx` dizin, `.dbf` öznitelik tablosu, `.prj` koordinat sistemi, `.cpg` karakter kodlamasıdır. Dosyalardan biri eksikse katman eksik ya da yanlış konumda açılır. | QGIS, ArcGIS, NetCAD, GDAL | Kullanılmadı. Parsel Sorgu'nun "İndir" seçeneklerinden biridir (Bölüm 3). |
| **GeoPackage** (`.gpkg`) | Tek dosyada bir SQLite veritabanı. Birden çok vektör katmanı, raster ve stil saklayabilir. OGC standardıdır ve Shapefile'ın alan adı ve dosya boyutu sınırları yoktur. | QGIS, ArcGIS Pro, GDAL | İklim hücreleri (`cells.gpkg`) ve örnek noktalar (`points.gpkg`). |
| **GeoJSON** (`.geojson`) | JSON metin biçiminde geometri ve öznitelik. Standarda göre koordinatlar WGS84 enlem/boylamdır. Web haritalarında yaygındır. | QGIS, web kütüphaneleri (MapLibre, Leaflet), metin editörü | İl sınırı (`malatya.geojson`), ilçe sınırları ve web haritası katmanları. Parsel Sorgu'nun indirme seçeneklerinden biridir. |
| **KML / KMZ** (`.kml`, `.kmz` = sıkıştırılmış KML) | Google Earth'ün XML biçimi. Geometri, öznitelik ve görünüm (renk, simge) birlikte saklanır. | Google Earth, QGIS | Kullanılmadı. Parsel Sorgu'nun indirme seçeneklerinden biridir. |
| **Esri File Geodatabase** (`.gdb` klasörü) | Esri'nin klasör tabanlı veritabanı. Çok katman, ilişki ve topoloji kuralları saklar. | ArcGIS. QGIS ve GDAL okuyabilir. | Kullanılmadı (ArcGIS lisansı yok). |
| **MapInfo TAB** (`.tab` + `.dat` + `.map` + `.id`) | MapInfo'nun çok dosyalı vektör biçimi. | MapInfo, QGIS | Kullanılmadı. |

## 4.2 CAD formatları

CAD dosyaları mühendislik çizimidir. Katman, blok ve yazı içerir. Coğrafi koordinat taşıyabilirler, fakat koordinat sistemi çoğu zaman dosyanın içinde değil, çizimi yapanın notunda kalır. Halihazır harita ve aplikasyon gibi belediye ve kadastro üretimleri bu formatlarda dolaşır.

| Uzantı | Ne tutar | Açan programlar | ÇORAK'ta |
|---|---|---|---|
| **DXF** (`.dxf`) | AutoCAD'in metin tabanlı değişim biçimi. Programlar arası aktarımda kullanılır. | AutoCAD, NetCAD, QGIS (okuma) | Kullanılmadı. Parsel Sorgu'nun indirme seçeneklerinden biridir. |
| **DWG** (`.dwg`) | AutoCAD'in kendi ikili (binary) biçimi. | AutoCAD; diğer programlar sürüme bağlı olarak okur. | Kullanılmadı. |
| **NCZ** (`.ncz`) | NetCAD'in çizim biçimi. Türkiye'de belediye ve harita bürolarında yaygındır. *Belediye halihazır haritalarının bu biçimde dağıtıldığı yaygın bir bilgidir; birincil kaynakla doğrulanmadı.* | NetCAD | Kullanılmadı. |

## 4.3 Raster formatları

| Uzantı | Ne tutar | Açan programlar | ÇORAK'ta |
|---|---|---|---|
| **GeoTIFF** (`.tif`) | TIFF görüntüsü artı gömülü koordinat bilgisi: projeksiyon, piksel boyutu ve köşe koordinatı. Bir ya da çok bant taşır, tamsayı ya da ondalıklı olabilir, "veri yok" (nodata) değeri tanımlanabilir. | QGIS, ArcGIS, GDAL, Python (rasterio) | Bütün harita ürünleri. |
| **Cloud-Optimized GeoTIFF** (COG, yine `.tif`) | İç düzeni karolara (ör. 512×512) bölünmüş ve küçültülmüş kopyaları (overview) içeren GeoTIFF. Program, dosyanın tamamını indirmeden yalnızca gereken parçayı okur. | GeoTIFF okuyan her program | 400 harita ürününün tamamı (Bölüm 5). |
| **JPEG 2000** (`.jp2`) | Dalgacık (wavelet) sıkıştırmalı görüntü. | QGIS, GDAL, SNAP | Sentinel-2'nin dağıtım biçimidir (`.SAFE` klasöründe her bant ayrı bir `.jp2`). ÇORAK veriyi Earth Engine üzerinden kullandığı için bu dosyalar indirilmedi. |
| **ECW** (`.ecw`) | Yüksek oranda sıkıştırılmış ortofoto biçimi. | ERDAS, QGIS (eklentiyle), Global Mapper | Kullanılmadı. |
| **ERDAS IMAGINE** (`.img`) | ERDAS'ın raster biçimi. | ERDAS, ArcGIS, QGIS | Kullanılmadı. |
| **ASCII Grid** (`.asc`) | Düz metin olarak raster; başlıkta köşe koordinatı ve hücre boyutu bulunur. | QGIS, ArcGIS | Kullanılmadı. |
| **DTED** (`.dt2`), **SRTM HGT** (`.hgt`) | Yükseklik modeli kareleri. | QGIS, GDAL | Kullanılmadı. Yükseklik Copernicus DEM'den, Earth Engine üzerinden alındı. |

## 4.4 Çok boyutlu formatlar (iklim ve atmosfer verisi)

İklim verisi "zaman × enlem × boylam" (bazen × yükseklik) küpleri olarak dağıtılır. Bir dosyada yüzlerce ay ve birden çok değişken bulunabilir.

| Uzantı | Ne tutar | Açan programlar | ÇORAK'ta |
|---|---|---|---|
| **NetCDF** (`.nc`) | Boyutları ve birimleri dosyanın içinde tanımlı çok boyutlu diziler. İklim verisinin standart biçimidir. | Python (xarray), Panoply, QGIS (mesh/raster), CDO | Aylık iklim verisi (`climate_monthly.nc`) ve SPEI-3 küpü (`spei3.nc`). ERA5-Land ve TerraClimate da bu biçimde dağıtılır. |
| **GRIB** (`.grib`, `.grb2`) | Meteoroloji kuruluşlarının (WMO) ikili biçimi. ECMWF ürünleri çoğunlukla GRIB'dir. | eccodes, xarray (cfgrib), Panoply | Kullanılmadı. ERA5-Land Earth Engine'den okundu. |
| **HDF4 / HDF5** (`.hdf`, `.h5`) | Hiyerarşik bilimsel veri. MODIS, SMAP ve benzeri NASA ürünleri bu biçimde dağıtılır. | Python (h5py), HDFView, GDAL | Kullanılmadı. |

## 4.5 Nokta bulutu

| Uzantı | Ne tutar | Açan programlar | ÇORAK'ta |
|---|---|---|---|
| **LAS / LAZ** (`.las`; `.laz` sıkıştırılmış hâlidir) | LiDAR ya da fotogrametriden elde edilen x, y, z noktaları. Nokta başına yansıma şiddeti ve sınıf (zemin, bina, bitki) bilgisi taşır. | CloudCompare, QGIS, LAStools, PDAL | Kullanılmadı. İnsansız hava aracı (İHA) çalışması "gelecek çalışma" kapsamındadır. |

## 4.6 Yardımcı dosyalar

Bir verinin "ana" dosyasının yanında duran küçük dosyalardır. Eksik olduklarında veri ya açılmaz ya da yanlış yerde görünür.

| Uzantı | Görevi | ÇORAK'ta |
|---|---|---|
| `.prj` | Shapefile'ın koordinat sistemi (WKT metni) | Kullanılmadı (GeoPackage ve GeoTIFF koordinat sistemini kendi içinde taşır). |
| World file: `.tfw`, `.jgw`, `.pgw` | Koordinatsız bir görüntünün (TIFF, JPEG, PNG) piksel boyutu ve köşe koordinatı, altı satır hâlinde | Kullanılmadı. |
| `.aux.xml` | GDAL ve QGIS'in yanına yazdığı istatistik ve histogram önbelleği | `outputs/maps/` içinde 5 adet. QGIS açarken üretti; silinebilir. |
| `.ovr` | Ayrı dosyada tutulan küçültülmüş kopyalar (overview) | Gerek kalmadı: COG'da overview dosyanın içindedir. |
| Metaveri: `.xml`, Landsat `_MTL.txt` | Sahnenin tarihi, sensörü, işleme düzeyi ve kalibrasyon katsayıları | Landsat sahneleri indirilmediği için dosya olarak yok. Aynı bilgiler Earth Engine'de görüntü özellikleri olarak okundu. |

## 4.7 Stil ve proje dosyaları

| Uzantı | Ne tutar | ÇORAK'ta |
|---|---|---|
| `.qml` (QGIS), `.sld` (OGC standardı), `.lyrx` (ArcGIS Pro) | Bir katmanın görünümü: renk skalası, sınıflar ve etiketler | Her harita için bir `.qml` (400 adet). Kuraklık sınıflarının renkleri ve etiketleri (şimdilik İngilizce, ör. "severe (VHI < 20)") bunlarda. |
| `.qgz` (QGIS projesi, sıkıştırılmış), `.aprx` / `.mxd` (ArcGIS) | Katman listesi, sırası, stilleri ve harita düzeni | `outputs/maps/corak_maps.qgz`. Bütün ürünleri tek tıkla açar. |
