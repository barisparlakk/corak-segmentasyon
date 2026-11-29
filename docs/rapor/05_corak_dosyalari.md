# 5. ÇORAK'ta kullanılan ve üretilen dosyalar

> Taslak (29 Kasım 2026). Format, koordinat sistemi, boyut, veri tipi, satır ve sütun bilgileri diskteki dosyalardan okundu (`rasterio`, `xarray`, `geopandas`, `pandas`). Dosyaların *nasıl üretildiğine* dair açıklamalar (ör. VHI referansının içeriği, mevsim ortalaması kuralı) betiklerden ve `docs/spec.md`'den alındı.

## 5.1 Kaynak verinin dağıtım biçimi ile bizim erişim yolumuz

Bir veri kaynağının **nasıl dağıtıldığı** ile ÇORAK'ın **ona nasıl eriştiği** farklı şeylerdir.

- **Dağıtım biçimi:** Landsat sahnesi USGS'den GeoTIFF bantları ve `_MTL.txt` metaverisi olarak indirilir. Sentinel-2 ise `.SAFE` klasörü içinde `.jp2` bantları olarak dağıtılır.
- **ÇORAK'ın erişimi:** bu projede **hiçbir uydu sahnesi dosya olarak indirilmedi**. Uydu, iklim ve arazi örtüsü verileri Google Earth Engine'de (proje `corak-515608`) bulut üzerinde işlendi. Bilgisayara yalnızca sonuçlar indirildi: nokta tabloları, aylık iklim değerleri ve referans rasterları.

| Veri | Kaynağın dağıtım biçimi | ÇORAK'ın erişimi (Earth Engine koleksiyonu) |
|---|---|---|
| Landsat 8/9 yüzey yansıtımı ve sıcaklık | GeoTIFF bantları + `_MTL.txt` (USGS EarthExplorer) | `LANDSAT/LC08/C02/T1_L2`, `LANDSAT/LC09/C02/T1_L2`, termal TOA için `…/T1_TOA` |
| Sentinel-2 yüzey yansıtımı | `.SAFE` klasörü, `.jp2` bantlar (Copernicus Data Space) | `COPERNICUS/S2_SR_HARMONIZED`, bulut maskesi `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED` |
| CHIRPS yağışı | GeoTIFF / NetCDF (UCSB CHC) | `UCSB-CHG/CHIRPS/PENTAD` |
| ERA5-Land sıcaklık | NetCDF / GRIB (Copernicus CDS) | `ECMWF/ERA5_LAND/DAILY_AGGR`, `…/HOURLY` |
| TerraClimate (çapraz kontrol) | NetCDF | `IDAHO_EPSCOR/TERRACLIMATE` |
| ESA WorldCover 2021 (arazi örtüsü) | GeoTIFF kareleri | `ESA/WorldCover/v200` |
| Copernicus DEM (yükseklik) | GeoTIFF kareleri | `COPERNICUS/DEM/GLO30_2024_1` (ayrıca `CGIAR/SRTM90_V4`) |
| İl sınırı | Shapefile / GeoPackage (FAO GAUL) | `FAO/GAUL/2025/level1` |
| İlçe sınırları (Faz 2) | GeoJSON (geoBoundaries, OSM kaynaklı, ODbL) | Doğrudan indirme |
| İlçe verimleri (Faz 2) | MEDAS web tablosu → CSV dışa aktarma (TÜİK) | MEDAS `kn=92`, ilçe düzeyi, CSV |

## 5.2 Girdi ve ara dosyalar (`data/`)

| Dosya | Format | İçerik (dosyadan okunan) | Boyut |
|---|---|---|---|
| `data/aoi/malatya.geojson` | GeoJSON, EPSG:4326 | 1 poligon (Malatya, GAUL 2025). Sütunlar: `GAUL0_NAME`, `GAUL1_CODE`, `GAUL1_NAME` | 100 KB |
| `data/climate/cells.gpkg` | GeoPackage, katman `cells`, EPSG:4326 | 1.189 kare hücre (0,05°; bunların 597'si ile kesişir). Sütunlar: `cell_id`, `row`, `col`, `lon`, `lat`, `frac_in` (il içindeki pay), `elev` | 384 KB |
| `data/climate/climate_monthly.nc` | NetCDF | Boyutlar: zaman 429 ay (1991-01 – 2026-09) × enlem 29 × boylam 41. Değişkenler: `P` (CHIRPS yağışı), `Tmax`, `Tmin`, `Tmean` (ERA5-Land). Ayrıca TerraClimate `tc_pr`, `tc_pet_raw` (408 ay, 2024-12'ye kadar) | 23 MB |
| `data/climate/spei3.nc` | NetCDF | Aynı ızgarada `spei3`, `P`, `PET` (Hargreaves), `D = P − PET` ve TerraClimate'ten `spei3_tc` | 19 MB |
| `data/climate/labels_cell_month.csv` | CSV | 53.730 satır: hücre × yıl × ay için `spei3`, sınıf (`cls`, `label`) ve eğitim/test kümesi (`split`) | 2,5 MB |
| `data/climate/split.json` | JSON | Dondurulmuş test yılları ve test blokları (`test_years`, `test_blocks`, `seed`, …) | küçük |
| `data/points/points.gpkg`, `points.csv` | GeoPackage (katman `points`), CSV | 14.779 sabit örnek pikseli. Sütunlar: `pid`, `cell_id`, `lc` (WorldCover sınıfı), `elev`, `lon`/`lat` ve UTM `x`/`y` | 2,3 MB / 1,4 MB |
| `data/features/features.csv.gz` | Sıkıştırılmış CSV | 1.344.889 satır (nokta × ay), 39 sütun: NDVI, EVI, SAVI, NDMI, LST, bunların z-anomalileri, VCI, TCI, VHI, Sentinel-2 indeksleri ve bir önceki ayın değerleri | 252 MB |
| `data/ref/vegmask.tif` | GeoTIFF (karolu, deflate), uint8, EPSG:32637, 30 m, 5.539 × 4.727 piksel | Bitki örtüsü maskesi (1 = ağaç/çalı/çayır/tarla) | 1,1 MB |
| `data/ref/vhi_ref_04…10.tif` | GeoTIFF, int16, nodata −32768, 30 m | Her ay için piksel bazında eğitim yılı NDVI/LST en küçük ve en büyük referansı | 7 × ~88 MB |
| `data/validation/districts.geojson` | GeoJSON, EPSG:4326 | 13 ilçe poligonu (`district`, `share_in`, `area_km2`) | 116 KB |
| `data/validation/yields_district.csv` | CSV | İlçe × yıl × ürün: hasat alanı (da), üretim (t), verim (kg/da), 2014–2025. TÜİK'in yeniden kullanım koşulları doğrulanana kadar yalnızca yerelde tutulur, depoda yoktur. | küçük |

## 5.3 Harita ürünleri (`outputs/maps/`)

Toplam **400 GeoTIFF**, hepsi **Cloud-Optimized GeoTIFF**. Dosya başlığında `LAYOUT=COG` ve `COMPRESSION=DEFLATE` yazar; karolar 512 × 512 pikseldir. Her `.tif` dosyasının yanında aynı adla bir `.qml` stil dosyası bulunur.

| Ürün | Adet | Izgara | Veri tipi, nodata | Not |
|---|---|---|---|---|
| `vhi_YYYY_MM.tif`: aylık VHI | 91 | EPSG:32637 (UTM 37N (kuzey)), 30 m, 5.539 × 4.727 | uint8, 255 | 2, 4, 8 ve 16 kat küçültülmüş kopyalar (overview). Renk tablosu dosyanın içinde, sınıflar Kogan 20/30/40. Dosya başına ~9–11 MB |
| `vhi_season_YYYY.tif`: mevsimlik VHI (Nisan–Ekim) | 13 | aynı | uint8, 255 | En az 4 geçerli ayın ortalaması |
| `spei3_YYYY_MM.tif`: aylık SPEI-3 | 90 | EPSG:4326, 0,05° (41 × 29 hücre) | float32, −9999 | 2026'da Ekim ayı yok: CHIRPS Eylül 2026'da bitiyor |
| `spei3_YYYY_MM_class.tif`: SPEI-3 sınıfı | 90 | aynı | uint8, 255; 0 = şiddetli … 3 = yok | Renk tablosu gömülü |
| `spei3_season_YYYY.tif` ve `_class.tif` | 13 + 13 | aynı | float32 / uint8 | |
| `spei6_YYYY_MM.tif`: aylık SPEI-6 (yan kontrol) | 90 | aynı | float32, −9999 | |
| **Toplam** | **400** | | | VHI ~1,2 GB, SPEI ~2 MB |

**Neden iki farklı koordinat sistemi var:**

- **VHI** uydu ızgarasında üretildi (UTM 37N (kuzey)). Bu ızgara Landsat'ın kendi ızgarasıyla birebir çakışır, bu yüzden piksel hiç yeniden örneklenmedi.
- **SPEI** iklim ızgarasında kaldı (0,05° coğrafi). Etiketin gerçek çözünürlüğü bu hücredir; 30 m'ye bölmek yanıltıcı bir ayrıntı izlenimi verirdi.

**Gömülü renk tablosu** sayesinde dosyalar stil dosyası olmadan da QGIS'te ve ArcGIS'te sınıf renkleriyle açılır. `.qml` dosyaları bunlara etiketleri ekler, ör. "severe (VHI < 20)".

**QGIS projesi:** `outputs/maps/corak_maps.qgz` bir ZIP arşividir. İçinde `corak_maps.qgs` (XML proje dosyası) ve bir stil veritabanı (`*_styles.db`) bulunur.

## 5.4 Tablolar, şekiller ve web haritası

- **Tablolar:** `outputs/tables/` altında 24 dosya (CSV ve TXT). Bunlar referans skorları, çapraz doğrulama kat sonuçları, karışıklık matrisleri ve VHI–SPEI uyumudur.
- **Şekiller:** `outputs/figures/` altında PNG dosyaları, ör. `maps_seasons.png`, `split_map.png`, `vhi_spei_agreement.png`.
- **Web haritası (Faz 2):** `web/data/` altında aynı haritaların web için hazırlanmış hâli bulunur.
  - 207 adet PNG kaplama: EPSG:3857, 90 m, 5 renkli palet.
  - `cells.geojson`: iklim hücreleri.
  - `series.json`: her hücrenin aylık VHI ve SPEI-3 dizisi.
  - `layers.json`: katman listesi ve köşe koordinatları.
  - Toplam ~27 MB. `web/build_tiles.py` bu dosyaların hepsini COG'lardan yeniden üretir.

## 5.5 Veri akışı özeti

```
Earth Engine (bulut)                         Bilgisayar
─────────────────────                        ──────────────────────────────────────────
Landsat 8/9, Sentinel-2  ──nokta × ay──▶     features.csv.gz ──▶ modeller, doğrulama
CHIRPS, ERA5-Land        ──hücre × ay──▶     climate_monthly.nc ──▶ spei3.nc ──▶ etiketler
Landsat NDVI/LST min-maks ──raster──▶        vhi_ref_*.tif ──▶ aylık/mevsimlik VHI COG
WorldCover, DEM, GAUL    ──raster/vektör──▶  vegmask.tif, points.gpkg, malatya.geojson
                                             outputs/maps/*.tif (400 COG) ──▶ QGIS, web haritası
```
