# Validation inputs: sources and licences

| File | Source | Licence / terms |
|---|---|---|
| `districts.geojson` | geoBoundaries gbOpen TUR ADM2 (boundary year 2021, derived from OpenStreetMap via osm-boundaries.com), downloaded 29 Nov 2026 | ODbL 1.0. © OpenStreetMap contributors, geoBoundaries |
| `yields_district.csv` | TÜİK, Bitkisel Üretim İstatistikleri, MEDAS `kn=92`, district level, CSV export 29 Nov 2026 | Kaynak: TÜİK. TÜİK's general reuse terms are not yet confirmed, so this file is **kept local and not in the repo**. Rebuild it by exporting the MEDAS table into `raw/` and running `src/s23_validation_data.py` |
| `district_predictors.csv` | Derived from ÇORAK's own sample-point features and SPEI-3 labels (`src/s23_validation_data.py`) | Project output |

The raw downloads are in `raw/`. They stay local and out of git.
