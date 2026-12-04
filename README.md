# ÇORAK: satellite drought detection for Malatya province

Can 30 m Landsat (and Sentinel-2) imagery detect agricultural drought across all of Malatya, Türkiye?
The ground truth is the climate drought index SPEI-3. A solo project: phase 1 ran 23–27 November 2026; phase 2 (validation, deep learning, final model, web map, report) runs to 18 December 2026.

- **Target:** SPEI-3 drought class per 0.05° climate cell and month (none > −0.5, mild −0.5 to −1.0, moderate −1.0 to −1.5, severe < −1.5), growing season April–October, 2014–2026.
- **Baseline:** the Vegetation Health Index (VHI = ½ VCI + ½ TCI) with Kogan's cut-offs 40 / 30 / 20.
- **Models:** XGBoost and Random Forest on per-pixel anomaly features. Model A uses Landsat 8/9, 2014–2026. Model B adds Sentinel-2, 2019–2026.
- **Evaluation:** test years 2021 and 2022 plus spatial test blocks. Both were fixed before any satellite data was seen.

The full specification, every decision and every result, with dates, is in [`docs/spec.md`](docs/spec.md).

## Main results

| Finding | Numbers |
|---|---|
| VHI follows SPEI-3 between seasons | Province seasonal means: r = 0.86 over the training years and 0.83 over all 13 years. Cell-month r = 0.53 |
| VHI does not separate cells within a month | Within-month r between cells = 0.01. Kogan VHI on the strict test set (test cells × 2021–22): macro F1 0.27, against 0.13 for "always none" |
| No machine-learning model beats VHI | The pre-registered XGBoost (v1) lost to "always none" on 2021–22 (macro F1 0.11 temporal and 0.10 strict test). In the redesigned v2, leave-one-year-out CV over 11 training years gives VHI with tuned cut-offs 0.30, the best XGBoost model 0.29 and Random Forest 0.28. No candidate passed the pass rule declared in advance, so the test years were not re-scored |
| The final model does not beat VHI on the test years either (phase 2) | The exploratory ridge model R8 (province plus cell, satellite inputs) reached 0.39 in nested CV against 0.30 for VHI tuned. Scored once on 2021–22, it got macro F1 0.21 temporal and 0.20 strict, against 0.22 / 0.22 for VHI tuned and 0.24 / 0.27 for Kogan VHI. See the [model card](docs/model_card.md) |
| Sentinel-2 adds nothing | Model B equals the Landsat-only model on the same years (2019+) |
| SPEI-6 is not a better target | VHI correlates slightly better with SPEI-6 (0.57 vs 0.53), but its classes are matched worse in CV |
| Per-scene temperature correction | Removes most of the Landsat scene seams in the monthly maps, but does not improve class agreement. Not adopted |

The main conclusion is that the limit is the label: a 5 km climate index compared with 30 m vegetation. It is not the model. At the seasonal scale, VHI is a usable drought signal. Within a month, it does not reproduce SPEI-3's cell-to-cell pattern.

**Known effects** (checked, see the spec):
- **April 2025 frost:** it lowered tree greenness in April–May 2025, which looks like drought in VHI.
- **February 2023 earthquakes:** no lasting vegetation change shows at the sample pixels.

## Phase 2 results (29 Nov – 3 Dec 2026)

Every test below was declared in [`docs/spec.md`](docs/spec.md) before its data was seen, and run once.

**Validation against data from outside the climate label:**

| Test | Result |
|---|---|
| V1: spring VHI against TÜİK district yields (dry wheat, 10 districts × 12 years) | r = +0.47 [+0.09, +0.64]: VHI tracks yields, with a thin margin. Against SPEI-3 (r +0.50) the comparison is inconclusive, and no signal beyond SPEI-3 is shown |
| V2: VHI against ERA5-Land root-zone soil moisture | Through time, it agrees as well as SPEI-3 does (cell-month r 0.51 against 0.53; seasons 0.85 against 0.86). Between cells it is inconclusive, and that reading is sensitive to how the label is built |
| V3: was 2022 a carry-over year? | Supported, with thin margins. In April–June 2022 the 28–100 cm soil moisture z was −0.56 and SPEI-12 −0.74, while SPEI-3 was +0.46 |
| The `s02` temperature-smoothing bug | 92.1% of classes are unchanged with native temperatures. Every conclusion stands except V2's between-cell reading |

**Deep learning in the same leave-one-year-out CV** (11 folds; mean macro F1, where VHI tuned is 0.302):

| Candidate | Mean CV macro F1 | Folds better than VHI tuned | Passes? |
|---|---|---|---|
| D1 per-pixel GRU (monthly sequences) | 0.257 | 3 / 11 | no |
| D2 per-cell GRU (cell percentiles) | 0.256 | 1 / 11 | no |
| D3 patch CNN (64 × 64 VHI patches at 90 m, leave-one-year-out references) | 0.282 | 2 / 11 | no |

No deep model passed the rule, so no test year was scored.

**Final model (exploratory search, then one test; [model card](docs/model_card.md)):**
- **How it was found:** an exploratory search, asked for by the user on 3 Dec, ran 31 configurations in three rounds. Each round was declared before it ran, and each held-out year was predicted by the configuration chosen on the other 10 years.
- **What was chosen:** a rule declared in advance picked **R8**: half a ridge regression of the province-month SPEI-3 on province satellite means (lags 0–2 and the previous season), half a cell-level ridge. Class cut-offs were tuned out of fold.
- **Freezing and testing:** the model was frozen and committed, then scored **once** on 2021–22.

| Final model R8 | Macro F1 [95% CI] | QWK | VHI tuned | Kogan VHI |
|---|---|---|---|---|
| **Temporal test 2021–22 (scored once)** | **0.207** [0.06, 0.33] | 0.100 | 0.215 | 0.242 |
| **Strict test (test cells × 2021–22)** | **0.197** [0.04, 0.32] | 0.112 | 0.223 | 0.274 |
| CV, nested estimate of the whole selection | 0.392 (8/11 folds better) | 0.414 | 0.302 | — |

The CV gain (+0.09) **was not confirmed** on the test years. The model is correct in the severe months of June–July 2021. It is wrong in the 2022 carry-over months: the vegetation was still dry while SPEI-3 was wet. In practice it is a province-month classifier: 97% of cells get the month's modal class. It is published as an experimental layer, and VHI stays the reference classification.

## Phase 3: every route to better scores (4 Dec 2026)

After the final model was not confirmed, four routes were declared in [`docs/spec.md`](docs/spec.md) ("Phase 3") and each was run once. Parallel subagents built the scripts, and each script was reviewed and committed before its single run.

| Track | Question | Result |
|---|---|---|
| C `s32_rescore.py` | Does a coarser task show clearer skill? | Binary drought (SPEI-3 < −1): R8 scores 0.697 against VHI tuned's 0.579, but is better in only 6 of 11 years, so the rule is not met. Seasonal classes: no clearer than VHI. An SPEI-12 target: nothing beats "always none" |
| D `s33_rainfed.py` | Do rainfed-only pixel means help? | No. 0.404 / 0.416 against R8's 0.423 |
| H `s34_hybrid.py` | Do antecedent climate inputs (carry-over) help? | No. 0.367 against 0.423. Climate persistence alone: 0.123–0.229 |
| A round 1 `s29`–`s35` | Does a 24-year MODIS record (2001–2026) help, with fresh test years 2004 and 2010? | Not with NDVI only. Overpass drift in both Terra and Aqua after 2021 breaks MODIS LST, so round 1 dropped it. Score 0.282 against "always none" at 0.269: rule not met |
| A round 2 `s31c`, `s36` | Full MODIS VHI on the years when Terra's overpass was stable (2001–2021, 19 years) | **Yes.** CV 0.362 against MODIS VHI Kogan's 0.293 (13 of 16 years). Scored once on the untouched 2004 + 2010: **0.398** temporal and **0.330** strict, against the best reference's 0.289 / 0.291. **Confirmed** by the declared reading. Severe drought is still missed (recall about 0), and the intervals overlap |

**Conclusion:**
- **Landsat routes (C, D, H):** none improves on R8.
- **The MODIS long record with a consistent thermal channel (A round 2):** the first model in the project whose CV gain held up on untouched test years. It is a province-month model at MODIS resolution, and it separates normal from mildly dry months; it under-calls severe drought.
- **Thermal channel:** on the same rows, MODIS VHI beats vegetation-only VCI by +0.046 (15 of 19 years).
- **Decision (4 Dec):** R8 remains the project's final model, and the web map is unchanged. MB5 is documented as an additional confirmed result, with no maps or web layer.

## Products

All products are Cloud-Optimized GeoTIFFs in `outputs/maps/` (about 1.2 GB, not in git; rebuild with `s17`–`s21`):

| File | Content |
|---|---|
| `vhi_YYYY_MM.tif` | Monthly VHI, 30 m, EPSG:32637, April–October 2014–2026 (91 maps), vegetation pixels only |
| `vhi_season_YYYY.tif` | Growing-season mean VHI per year (13 maps). The main product |
| `spei3_YYYY_MM.tif`, `spei6_YYYY_MM.tif` | SPEI-3 / SPEI-6 on the 0.05° climate grid, clipped to the province |
| `*_class.tif` | SPEI-3 drought classes, monthly and seasonal |
| `model_YYYY_MM_class.tif`, `model_season_YYYY_class.tif` | Final-model SPEI-3 class (experimental), monthly and seasonal (modal month), 0.05° grid, from `s28_final_model.py product` |
| `corak_maps.qgz` | QGIS project with every layer grouped and styled, and an OpenStreetMap base map |

The final model's predictions for every cell-month are also in git as `outputs/tables/final_model_predictions.csv.gz`. Columns: score, class, pixel count, and flags for buffer cells and mean-filled inputs. The frozen model itself is `outputs/models/final_model.joblib` and `.json`.

**Web map** (`web/`): a static MapLibre page with VHI, SPEI-3 and model layers (season and month), a per-cell series of VHI, SPEI-3 and soil moisture, plus SPEI-3 and model class strips, and Turkish notes. Build it with `make web` and serve it with `make serve`.

Class rasters carry an embedded colour table, so QGIS and ArcGIS show the drought classes without any style file. A QGIS `.qml` style sits next to every raster.

Monthly maps show straight-edged blocks along Landsat path edges. This is weather on the acquisition date in the uncorrected thermal band; the seasonal maps mostly smooth it out.

Quick looks: [`outputs/figures/maps_seasons.png`](outputs/figures/maps_seasons.png) and `outputs/figures/maps_<year>.png`.

## Repository layout

```
src/              pipeline scripts s01–s28 and config.py (run from src/)
tests/            pytest suite (data-dependent tests skip without data/)
web/              static web map (build_tiles.py, index.html)
docs/spec.md      specification and results log
docs/model_card.md  the final model: use, inputs, evaluation, limits
docs/rapor/       report chapters (Turkish)
docs/sunum/       advisor presentation (Turkish) snapshots and figures
data/aoi/         province boundary (FAO GAUL 2025)
data/climate/     climate cells, train/test split, SPEI-3/6 labels (cell-month)
data/points/      fixed vegetation sample pixels and strata
data/preds/       cell-month predictions of the baseline and v1 model
outputs/tables/   scores, CV folds, agreement checks
outputs/models/   model files and CV decisions
outputs/figures/  figures
```

Not in git (rebuilt by the scripts): `data/features/` (pixel-month tables), `data/ref/` (per-pixel VHI references), `outputs/maps/`, and the `*.nc` / `*.gpkg` / `*.tif` files.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| Labels | `s01_aoi.py` | Province boundary; checks that the 30 m grid matches Landsat |
| | `s02_climate_download.py` | Monthly CHIRPS precipitation and ERA5-Land temperature per 0.05° cell, 1991–2026 (TerraClimate as a cross-check) |
| | `s03_spei.py`, `s04_spei_checks.py` | SPEI-3 (Hargreaves PET, generalized logistic fit by L-moments, 1991–2020 reference) and its checks |
| | `s05_split.py`, `s06_split_checks.py` | Freezes the test years and the spatial test blocks (`data/climate/split.json`) |
| Features | `s07_points.py` | Fixed vegetation sample pixels per climate cell (WorldCover 2021) |
| | `s08_landsat.py`, `s08b_landsat_lst.py`, `s09_sentinel2.py` | Monthly Landsat 8/9 indices, TOA-based land surface temperature, Sentinel-2 indices at those pixels |
| | `s10_indices.py`, `s11_day2_checks.py` | VCI / TCI / VHI and anomaly features (leave-one-year-out climatology); coverage checks |
| Evaluation | `s13_eval.py` | Shared loading and scoring (cell-month majority vote, macro F1, QWK, bootstrap intervals) |
| | `s14_baseline.py` | VHI baseline and VHI–SPEI-3 agreement |
| | `s15_models.py` (`A`, `A19`, `B`; `A rf`) | XGBoost (and Random Forest) candidates in leave-one-year-out CV against reference rules, with the pass rule declared in advance. `s15_models_v1.py` is the original, pre-registered run |
| | `s16_timescale.py` | Which SPEI window (1–12 months) vegetation follows |
| Maps | `s17_vhi_climatology.py` | Per-pixel VHI references (min/max over the training years) |
| | `s18_maps.py`, `s20_finalize_maps.py` | Monthly and seasonal VHI and SPEI maps, vegetation mask, colours |
| | `s19_quicklook.py`, `s21_qgis_project.py` | Figures and the QGIS project |
| Checks | `s08c_lst_corrected.py`, `s22_lst_correction_eval.py` | Per-scene air-temperature correction of the thermal band and its evaluation (not adopted) |
| Slides | `s12_deck_maps.py` | Maps for the presentation |
| Phase 2: validation | `s23_validation_data.py`, `s23_soil_moisture.py` | District polygons and predictors, TÜİK district yields (kept local), ERA5-Land soil moisture layers 1–4 |
| | `s24_validation.py`, `s24b_validation_sm.py` | V1 (VHI vs district yields), V2 (vs soil moisture), V3 (2022 carry-over) |
| | `s02b_temperature_check.py`, `s24c_sensitivity_native.py` | The `s02` temperature-smoothing check and the sensitivity of every result to it |
| Phase 2: deep learning | `s25_dl_dataset.py` | Monthly sequences per pixel (D1) and per cell (D2), the same folds and rows as `s15` |
| | `s26_dl_models.py` | D1 per-pixel GRU and D2 per-cell GRU in the leave-one-year-out CV, with the same pass rule |
| | `s26b_d3_probe.py`, `s26c_d3_data.py`, `s26d_d3_model.py` | D3 patch CNN: Earth Engine cost probe, 90 m NDVI/LST, leave-one-year-out VHI patches |
| Phase 2: final model | `s27_search.py` (`run`, `run2`, `run3`) | Exploratory search E: 31 configurations in three declared rounds, nested leave-one-year-out CV |
| | `s28_final_model.py` (`select`, `freeze`, `test`, `product`) | The declared selection, the frozen model, the single test scoring, and the maps and CSV |
| Web map | `web/build_tiles.py`, `web/index.html` | Static MapLibre map: VHI, SPEI and model layers, per-cell series, downloads |
| Phase 3 | `s29_labels_long.py`, `s30_modis_pull.py`, `s30b_aqua_viewtime.py`, `s31*_modis_*.py`, `s32_rescore.py`, `s33_rainfed.py`, `s34_hybrid.py`, `s35_modis_search.py`, `s36_modis_vhi_search.py`, `s36b_test_refs.py`, `s36c_test_detail.py` | Long labels and new test years, MODIS pull and features, tracks C, D, H and A (rounds 1–2), each run once (see `docs/spec.md` "Phase 3") |

## Running it

Requirements:
- Python 3.12.
- A Google Earth Engine project with access to the Earth Engine API; set `GEE_PROJECT` in `src/config.py`.
- On macOS, XGBoost needs OpenMP: `brew install libomp`.

Set up and test (checked from a fresh `git clone` on 4 Dec 2026: 15 tests pass, and 1 data-dependent test is skipped):

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt   # or: make setup
.venv/bin/python -m pytest                                                                    # or: make test
```

`requirements.txt` pins the direct dependencies. `requirements-lock.txt` is the full environment snapshot.

The pipeline:

```bash
source .venv/bin/activate
earthengine authenticate
cd src
python s01_aoi.py        # then s02 ... s24 in order; each script says what it writes
```

`make help` lists the targets: `setup`, `test`, `selftest`, `dl-dataset`, `final-select`, `final-product`, `web` and `serve`. The declared single runs (the D1–D3 CV, search rounds 1–3, and the final model's `freeze` and `test`) are not targets: each ran once, and `freeze` and `test` refuse to run again.

Versions used:

| Package | Version |
|---|---|
| earthengine-api | 1.7.53 |
| numpy | 2.5.5 |
| pandas | 3.1.1 |
| xarray | 2026.9.0 |
| scipy | 1.18.1 |
| spei | 0.8.3 |
| scikit-learn | 1.9.1 |
| xgboost | 3.4.1 |
| rasterio | 1.5.2 (GDAL 3.12.2) |
| geopandas | 1.2.0 |
| matplotlib | 3.11.2 |
| torch | 2.15.0 |
| joblib | 1.6.0 |
| pytest | 9.2.0 |

Earth Engine Community tier note: the full run used up the 150 EECU-hour monthly quota. `s18_maps.py` therefore fetches the maps in small blocks with retries instead of batch exports.

`s21_qgis_project.py` runs with QGIS's own Python, for example on macOS:

```bash
QGIS=/Applications/QGIS-final-4_2_3.app/Contents
QT_QPA_PLATFORM=offscreen PYTHONPATH=$QGIS/Resources/python3.12/site-packages $QGIS/MacOS/python s21_qgis_project.py
```

## Data sources

- Landsat 8/9 Collection 2 Level-2 and Level-1 TOA (USGS).
- Sentinel-2 L2A with Cloud Score+ (ESA / Google).
- CHIRPS precipitation (UCSB CHC).
- ERA5-Land (ECMWF / Copernicus).
- TerraClimate (cross-check only).
- ESA WorldCover 2021.
- FAO GAUL 2025 boundaries.

All are accessed through Google Earth Engine.
