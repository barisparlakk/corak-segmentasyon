# ÇORAK specification (fixed on Mon 23 Nov 2026)

Every later step reads from this sheet and from `src/config.py`. Changing anything here after Tuesday invalidates the evaluation.

## Study area and grids

| Item | Value | Why |
|---|---|---|
| Study area | Malatya province, FAO GAUL 2025 level 1 (`data/aoi/malatya.geojson`), 12,251 km² | Official boundary, current release |
| Satellite grid | EPSG:32637 (UTM 37N), 30 m, pixel corners at 15 m (mod 30) | Whole province is in zone 37. The offset matches the Landsat C2 scenes, so Landsat is never resampled |
| Climate (label) grid | CHIRPS native 0.05° grid, EPSG:4326. Cell `row = floor((50 − lat)/0.05)`, `col = floor((lon + 180)/0.05)`, `cell_id = row·100000 + col` | Each label cell is identified exactly the same way locally and in Earth Engine |
| Climate cells | 597 touch the province, 507 are at least 50% inside. Elevation 680–2,401 m | |

## Calendar

| Item | Value |
|---|---|
| Satellite seasons | 2014–2026, April–October, monthly composites. 2026 covers April–September only, because CHIRPS ends at September 2026 |
| Model A | Landsat 8/9 features, 2014–2026 |
| Model B | Landsat 8/9 + Sentinel-2 features, 2019–2026 (6 training seasons: 2019, 2020, 2023, 2024, 2025, 2026) |
| Climate record | January 1991 to September 2026. Every month is checked for completeness (6 CHIRPS pentads and all ERA5-Land days) |
| SPEI reference period | 1991–2020 (WMO climate normal) |

## Climate data and SPEI-3

| Item | Value | Why |
|---|---|---|
| Precipitation | CHIRPS pentads summed per month | Complete through September 2026. Annual mean 474 mm over the province |
| PET | Hargreaves (FAO-56) from ERA5-Land daily Tmax, Tmin and Tmean | Needs only temperature. One consistent source for 1991–2025 |
| Why not TerraClimate | It ends in December 2024. Kept as an independent cross-check | |
| 2026 | Very wet per CHIRPS: 558 mm in January–September against a normal of 314 mm. Every 2026 cell-month is "none" except one "mild". It adds wet-season training examples but no drought examples | |
| SPEI fit | Generalized logistic, unbiased L-moments, per cell and calendar month, on 1991–2020 | Same method as the reference R `SPEI` package. Valid for negatively skewed dry months |
| Accumulation | 3 months | Matches how fast vegetation responds |

**Validity checks** (`src/s04_spei_checks.py`, `outputs/figures/spei_checks.png`):

| Check | Expected | Result |
|---|---|---|
| Reference mean per cell-month | 0 | +0.007 |
| Reference SD per cell-month | 1 | 0.98 |
| Share below −0.5 / −1.0 / −1.5 | 30.9% / 15.9% / 6.7% | 31.0% / 16.2% / 6.6% |
| Correlation with the `spei` package (maximum likelihood) | high | 0.994–0.996 |
| Province-mean correlation with TerraClimate SPEI-3 | high | 0.84 |

## Drought classes

| Class | SPEI-3 (target) | VHI (baseline) |
|---|---|---|
| None | ≥ −0.5 | ≥ 40 |
| Mild | −1.0 to −0.5 | 30–40 |
| Moderate | −1.5 to −1.0 | 20–30 |
| Severe | < −1.5 | < 20 |

Every Landsat pixel takes the SPEI class of the climate cell containing it, for the same month.

## Train/test split (fixed before any satellite data was seen)

- **Test years:** 2021 and 2022.
  - 2021 is the driest season of 2019–2025 (June–August SPEI-3 = −2.13).
  - 2022 is near-normal (season mean −0.16). 2019 is closer to zero but has no severe cell-months, so it would leave the class unscored.
  - Together they contain all four classes: 2,846 / 1,102 / 792 / 2,358 cell-months (none / mild / moderate / severe).
  - Both lie inside 2019–2025, so Models A and B are scored on the same seasons.
- **Test blocks:** two pairs of adjacent 5×5-cell blocks (`47_874`, `46_874`, `47_871`, `46_871`, block = `row//5 _ col//5`).
  - They cover 92 cells (15%) and span 691–2,230 m elevation.
  - They were chosen by elevation-stratified sampling. Of 60 candidate layouts, this one loses the fewest cells to the buffer (paired layouts lose 55 on average versus 90 for scattered ones).
- **Buffer:** 50 cells within one cell of a test block. They are used for neither training nor testing.
- **Training:** 455 cells.
- **Files:** `data/climate/split.json`, `data/climate/cells_split.csv`, `outputs/figures/split_map.png`.

**Split checks** (`src/s06_split_checks.py`):

Cell-months per class in each scored set (growing season, 2014 to September 2026):

| Set | Severe | Moderate | Mild | None |
|---|---|---|---|---|
| Train | 5,638 | 4,910 | 4,346 | 19,686 |
| Temporal test | 1,981 | 757 | 961 | 2,671 |
| Spatial test | 1,110 | 1,035 | 917 | 3,930 |
| Strict test | 501 | 120 | 219 | 448 |

- **Class coverage:** every class is present in every set. Moderate is thin in the strict set (120).
- **Land cover:** test cells resemble training cells in vegetated share (0.93 vs 0.90) and mean elevation (1,379 vs 1,409 m). They have less cropland (8% vs 15%), so report metrics per land-cover type as well.
- **Variance:** 96% of SPEI-3 variance in the growing season is between months; only 5% is between cells within a month.
  - The labels are close to province-wide, so the effective sample is about 90 season-months, not tens of thousands of pixels.
  - The temporal test is the meaningful one. The spatial test mainly checks that the satellite features transfer across terrain.

**Reported results:**
1. Test years in training blocks (temporal generalization).
2. Test blocks in training years (spatial generalization).
3. Test blocks in test years (strictest). This is the headline result.

**Leakage rules:**
- VCI/TCI min/max and any feature scaling are computed from training years only.
- The SPEI reference period (1991–2020) is part of the label definition, not a fitted model parameter.
- Label resolution is about 5 km, so metrics are computed per cell-month by majority vote of pixel predictions, not per pixel.

## Day 2: satellite features (plan day 2, run Mon 23 Nov)

### Fixed pixels (`src/s07_points.py`)
- **What:** 14,779 pixels, 25 per climate cell (593 cells; a few small border cells have fewer), stratified random sample with seed 42.
- **Where they sit:** exactly on Landsat 30 m pixel centres (checked). Each pixel has at least 2/3 WorldCover vegetation cover. The cell_id of each pixel matches `config.cell_rc` (checked).
- **Files:** `data/points/points.csv` and the Earth Engine asset `projects/corak-515608/assets/corak_points`.
- **WorldCover classes of the pixels:** grassland 78%, cropland 16%, tree 6%.

### Monthly values, March–October 2014–2026 (`s08`, `s08b`, `s09`)

| Source | Values | Notes |
|---|---|---|
| Landsat 8/9 Level-2 | NDVI, EVI, SAVI, NDMI | Per-scene scale/offset from metadata. QA_PIXEL cloud, shadow, snow and cirrus masked, plus saturation. Monthly median |
| Landsat 8/9 Level-1 TOA | LST_TOA | Used for TCI and as a feature, for every pixel (see below) |
| Sentinel-2 L2A, 2019–2026 | NDVI, EVI, NDMI, NDRE | Cloud Score+ ≥ 0.6, SCL snow masked. Reflectance is averaged over each 30 m Landsat footprint before computing indices. Monthly median |

**Pilot checks:**
- Values are identical to a single scene's own pixels (100%).
- No rows were lost.
- Lowland cropland NDVI peaks in May. July LST is about 46 °C.

**Why the temperature is LST_TOA, not Landsat ST_B10:**
- **The gap:** Level-2 surface temperature is empty wherever the ASTER GED emissivity database has no data (`ST_EMIS` is masked). Over Malatya that is a north–south strip, roughly 38.0–38.65° E, holding 1,348 pixels (9%), in every year.
- **The method:** LST_TOA is the single-channel method applied to TOA band-10 brightness temperature, with NDVI-threshold emissivity (Sobrino et al. 2004). It is available for 100% of pixels.
- **Agreement:** against ST_B10 where both exist, r = 0.988, with a stable bias of −5.1 °C (no atmospheric correction) and SD 1.9 °C.
- **Why the bias doesn't matter:** TCI compares each pixel with its own history, so a stable bias cancels.
- **ST_B10:** kept in the tables for comparison only, never used as a feature.

**Coverage** (share of pixel-months with valid VHI):

| Elevation | April | May | June | July | August | September | October |
|---|---|---|---|---|---|---|---|
| < 1,000 m | 0.99 | 0.98 | 1.00 | 1.00 | 1.00 | 0.99 | 0.97 |
| > 2,000 m | 0.46 | 0.90 | 0.99 | 1.00 | 0.99 | 0.97 | 0.91 |

April above 2,000 m is the only weak spot, mostly because of snow.

### Indices and features (`s10_indices.py`, `data/features/features.csv.gz`)
- **Size:** 1,344,889 pixel-months (April–October).
- **VCI, TCI, VHI:** per pixel and calendar month, with min/max from training years only (all years except 2021 and 2022) and at least 5 valid years. Changed on day 3: a training year now uses the *other* training years (see Day 3). VHI exists for 96.7% of pixel-months.
- **Out-of-range values:** 17.5% of test-year VCI values fall outside 0–100, as expected because their extremes were not in the reference. VHI classes use the clipped VHI (`VHI_clip`); models get the unclipped values.
- **Model features:** z-scores per pixel and calendar month against training-year mean and SD (NDVI, EVI, SAVI, NDMI, LST_TOA, and the Sentinel-2 indices), plus the previous month's z (lag 1, which is why March is extracted).
  - Sentinel-2 z-scores use its 6 training seasons.
  - Observation counts (NOBS) are for diagnostics only.

### Class coverage after cloud gaps (`s11_day2_checks.py`)
A cell-month is evaluable when at least 5 of its pixels have a valid VHI.

| Set | Severe | Moderate | Mild | None |
|---|---|---|---|---|
| Train | 5,506 / 5,638 | 4,818 / 4,910 | 4,292 / 4,346 | 19,039 / 19,686 |
| Temporal test | 1,922 / 1,981 | 750 / 757 | 929 / 961 | 2,615 / 2,671 |
| Spatial test | 1,110 / 1,110 | 1,019 / 1,035 | 917 / 917 | 3,871 / 3,930 |
| Strict test | 474 / 501 | 120 / 120 | 219 / 219 | 448 / 448 |

Every class stays scoreable in every set.

### Irrigation proxy and reporting strata (`data/points/points_flags.csv`)
- **Summer-green:** mean July–August NDVI over training years above 0.345 (Otsu threshold). 22% of pixels qualify, but this also catches 96% of WorldCover tree pixels (natural forest, orchards) and some high meadows.
- **Irrigation proxy:** summer-green **and** cropland or grassland **and** below 1,500 m.
  - This is not a validated irrigation map.
  - It is used only to report results separately, never as a model feature.
- **Strata:** rainfed/pasture 12,169 pixels, likely irrigated 1,773 (12%), tree/shrub 837.

### First look at the signal (training years, cell-month means vs SPEI-3)

| Stratum | VHI | VCI | TCI | LST_TOA z |
|---|---|---|---|---|
| All | 0.51 | 0.37 | 0.45 | −0.46 |
| Rainfed/pasture | 0.52 | 0.39 | 0.45 | −0.46 |
| Likely irrigated | 0.41 | 0.21 | 0.43 | −0.45 |
| Tree/shrub | 0.33 | 0.10 | 0.40 | −0.41 |

- **Greenness is decoupled where water is not limiting.** In irrigated land and trees, VCI barely follows drought, because irrigation and deep roots keep plants green.
- **Temperature still responds everywhere.** TCI holds at about 0.40–0.45 in every stratum.
- This is the expected physical picture and supports combining both in VHI and in the models.

### Real maps for the presentation (`s12_deck_maps.py`, `outputs/figures/maps/`)
Elevation, slope, Sentinel-2 true colour and NDVI (June–mid-July 2025), WorldCover land cover, and a Malatya city close-up. All in UTM 37N, clipped to the province.

## Day 3: baseline and first models (plan day 3, run Mon 23 Nov)

Scripts: `s13_eval.py` (shared scoring), `s14_baseline.py`, `s15_models_v1.py`, `s15_models.py` (v2).
Tables in `outputs/tables/`, cell-month predictions in `data/preds/`.

### Scoring rules (identical for every method)
- **Rows:** pixel-months with a valid VHI. Buffer cells are never used.
- **Scored cell-months:** at least 5 pixels with a valid VHI.
- **Cell-month class:** majority vote of the pixel classes. Ties go to the tied class closest to the mean pixel class; a remaining tie goes to the drier class.
- **Metrics:** macro F1, quadratic-weighted kappa (QWK), accuracy and recall per class. 95% intervals come from a bootstrap over year-months.
- **Small test sample:** the temporal test has only 14 year-months, so its intervals are wide.

### VHI baseline on the test sets (`baseline_scores.csv`)

| Method | Temporal test F1 / QWK | Strict test F1 / QWK | Spatial test F1 / QWK |
|---|---|---|---|
| Always none | 0.15 / 0 | 0.13 / 0 | 0.18 / 0 |
| VHI Kogan 20/30/40 | 0.24 / 0.02 | 0.27 / 0.13 | 0.33 / 0.32 |
| VHI, cut-offs refitted on train (20/35/50) | 0.22 / 0.00 | 0.22 / 0.10 | 0.36 / 0.35 |

- **Spatial test:** it shares its months with training, so its scores are optimistic.
- **Kappa:** every test-year interval includes 0.
- **Recall:** VHI recognises severe drought best (severe recall 0.52 temporal, 0.38 strict).
- **2022 is the key finding.** The satellites see 2022 as nearly as stressed as 2021 (season median VHI 29 vs 25), while SPEI-3 calls it near-normal or wet until August.
  - This sinks every satellite method in that year, VHI included.
  - One possible reason is carry-over from the 2021 drought (soil and groundwater, perennial plants), which a 3-month window cannot see. This is untested. SPEI-6 did not improve class agreement in training-year CV, so it is not confirmed there either.

### VHI–SPEI agreement (training years and training cells only, `vhi_spei_agreement.txt`)
- **Cell-month correlation:** r = 0.53. It is highest in April, June and October (0.63–0.68).
- **Lag:** VHI matches SPEI-3 of the same month best (r = 0.53). Lagged SPEI does worse: 0.43 at one month earlier, 0.45 at two months earlier, 0.40 at one month later.
- **Season mean per year:** r = 0.86. Satellites see dry and wet years clearly.
- **Within-month correlation between cells:** r = 0.01.
  - Inside one month, VHI does not rank which cells are drier.
  - Within-month label variance is small (about 4% of the total), so this r would be low in any case.
  - The thermal scene seams found on day 4 (see below) may also contribute. This is a hypothesis, not tested per Landsat path.
  - In effect, the province has one drought state per month: about 76 independent training samples, not 1.2 million rows.

### Model A v1, the pre-registered run (`*_v1_*`, `s15_models_v1.py`)
- **Setup:**
  - XGBoost classifier.
  - Features: indices, z-anomalies, previous-month z, VCI/TCI/VHI, month, elevation, land cover.
  - Tuning: leave-one-year-out CV.
- **Test result:** temporal F1 0.11 / QWK −0.03, strict F1 0.11 / QWK 0.02. This is worse than "always none".
- **Likely causes:**
  - **The calendar plus class weights.** In training years, August–September are often severe (25–32%), and class weighting lifts that prior above "none". The model predicts severe drought every August–September in both 2021 and 2022.
  - **The two test years look alike to the satellites but not to SPEI.** Median NDVI z is −0.75 in 2021 and −0.56 in 2022; LST z is +0.61 and +0.50.
  - So near-identical predictions would follow even without a calendar effect.
  - Dropping `month` and the raw levels later moved CV only from about 0.28 to 0.29, so the calendar is not the whole story.
- **Status:** this test-year result stands as the one pre-registered score.

### Changes after v1 (decided on training years only)
1. **Leave-one-year-out climatology (s10).** A training year's min/max/mean/SD now come from the other training years, so training anomalies are built exactly like test-year ones.
   - Training-year VCI is now outside 0–100 in 18% of cases, against 17.5% in test years. Before this change it was 0% by construction.
   - Test-year features are unchanged. v1 features are kept as `features_v1.csv.gz`.
2. **Anomaly-only features:** no month and no raw levels.
3. **CV against references, fold by fold.** References: always none, calendar (most common class per month), VHI Kogan, and VHI with refitted cut-offs.
   - Candidates, declared in advance: C1 XGB classifier with anomalies and cell means; C2 XGB regressor of SPEI-3 with cell means; C3 the same regressor without cell means.
   - **Pass rule, declared before running:** mean CV macro F1 at least 0.03 above the best reference, and better in at least 2/3 of folds.

### v2 cross-validation result (`*_v2_cv_summary.csv`): no model passes

Mean leave-one-year-out macro F1 / QWK:

| Method | Model A, 11 folds | A features 2019+, 6 folds | Model B (+Sentinel-2), 6 folds |
|---|---|---|---|
| Always none | 0.21 / 0 | 0.22 / 0 | 0.22 / 0 |
| Calendar | 0.25 / 0.10 | 0.22 / 0.15 | 0.22 / 0.15 |
| VHI Kogan | 0.29 / 0.20 | 0.29 / 0.24 | 0.29 / 0.24 |
| **VHI tuned (best reference)** | **0.30 / 0.22** | **0.29 / 0.24** | **0.29 / 0.24** |
| C1 classifier + cell means | 0.29 / 0.24 | 0.27 / 0.17 | 0.26 / 0.18 |
| C2 regressor + cell means | 0.26 / 0.20 | 0.24 / 0.12 | 0.25 / 0.13 |
| C3 regressor, pixel only | 0.25 / 0.16 | 0.23 / 0.10 | 0.24 / 0.10 |

- **The models are indistinguishable from VHI.**
  - None passes the declared rule, so no model was re-scored on 2021–2022.
  - C1's kappa is slightly above VHI tuned for Model A (0.24 vs 0.22), but every gap is inside the fold-to-fold spread (SD about 0.05 in F1).
- **Random Forest was not run.** It uses the same features, and the bottleneck is the label, not the learner.
- **Sentinel-2 adds nothing.** Model B equals the Landsat-only model on the same years.
- **Conclusion for monthly SPEI-3 classes at 5 km:** machine learning on these satellite features does not add skill over VHI. The limits are the label and the monthly composites, not the classifier:
  - only about 76 independent year-months
  - no shared within-month spatial signal
  - vegetation that is decoupled from SPEI by irrigation, trees and wet-year greening
  - acquisition-date artefacts in monthly Landsat composites, mostly in the thermal band (day 4)

### Random Forest in the same CV (Fri 27 Nov, `s15_models.py A rf`, tables `A_v2_rf_cv_*`)
- **Candidates, declared before running:** C4 (RF classifier) and C5 (RF regressor of SPEI-3, cut like C2). Both use the anomaly and cell-mean features of C1/C2.
  - 300 trees, min_samples_leaf 100, max_features sqrt, max_samples 0.7, seed 0. C4 uses class-balanced weights.
  - Same references and the same pass rule as v2.
- **Result (Model A, 11 folds):** C4 0.281 (beats VHI tuned in 5/11 folds), C5 0.259 (3/11), VHI tuned 0.302, VHI Kogan 0.285. The references are identical to the v2 run.
- **No candidate passes, so the test years were not scored.** Random Forest is slightly below XGBoost C1 (0.290). The "RF/XGBoost" core of the plan is now fully tested, and neither beats VHI.

### Which SPEI window does vegetation follow? (`s16_timescale.py`, training years only)

| SPEI window (months) | 1 | 3 | 6 | 9 | 12 |
|---|---|---|---|---|---|
| r with cell-month VHI | 0.49 | 0.53 | **0.57** | 0.54 | 0.49 |
| r with NDVI z | 0.21 | 0.37 | **0.57** | 0.57 | 0.54 |
| r with LST z | **−0.52** | −0.46 | −0.38 | −0.34 | −0.29 |
| r of season means per year (n = 11) | 0.70 | 0.86 | **0.91** | 0.87 | 0.81 |

- **Greenness follows a 6-month window best.** Surface temperature follows the shortest window best.
- **SPEI-3 was never the best match.** It was fixed on day 1 as an assumption ("matches how fast vegetation responds").
- **Switching to SPEI-6 is a spec change.** It would move the target, so it is a decision for the user, not made here. No test-year values were looked at for this check.

**SPEI-6 classes in the same CV (Tue 24 Nov, `s15_models.py A spei6`, training years only, never test-scored).** The user chose to keep SPEI-3 and run SPEI-6 as a side check.
- Mean leave-one-year-out macro F1 / QWK:
  - VHI tuned 0.27 / 0.19
  - VHI Kogan 0.26 / 0.18
  - C1 0.23 / 0.09, C2 0.24 / 0.09, C3 0.26 / 0.10
  - always none 0.26 / 0
- No model passes.
- Every method agrees with the SPEI-6 classes *less* than with the SPEI-3 classes, even though the plain correlation is higher. The class boundaries matter more than the correlation.
- **Decision: the target stays SPEI-3.**

## Day 4: map products (plan day 4, run Tue 24 Nov)

Scripts:
- `s17_vhi_climatology.py`: per-pixel training-year min/max reference.
- `s18_maps.py`: monthly VHI and SPEI maps.
- `s20_finalize_maps.py`: mask, colours, seasonal maps.
- `s19_quicklook.py`: figures.

Output goes to `outputs/maps/` (about 1.2 GB, not in git). Figures are `outputs/figures/maps_<year>.png` and `maps_seasons.png`.

### Products (all Cloud-Optimized GeoTIFF)

| File | Content | Grid |
|---|---|---|
| `vhi_YYYY_MM.tif` | Monthly VHI 0–100 (uint8, 255 = no data), April–October 2014–2026, 91 maps | 30 m UTM 37N, Landsat-aligned, 5,539 × 4,727 px |
| `vhi_season_YYYY.tif` | Mean of the monthly VHI, April–October, needing at least 4 valid months | same |
| `spei3_YYYY_MM.tif`, `spei6_YYYY_MM.tif` | SPEI value (float32, −9999 = no data) | 0.05° CHIRPS grid, EPSG:4326, the 597 cells touching the province |
| `spei3_season_YYYY.tif` | Mean monthly SPEI-3, April–October | same |
| `*_class.tif` | SPEI-3 classes as uint8 (0 severe, 1 moderate, 2 mild, 3 none) | same |

- **Styling:**
  - Every uint8 raster carries an embedded colour table with the drought-class colours, so QGIS and ArcGIS both show the classes without a style file.
  - A QGIS `.qml` with the same name sits next to every raster.
  - The float SPEI rasters need a style in ArcGIS. The `_class` versions do not.
- **Vegetation mask:** the same rule as the sample points. At least 2/3 of the 30 m pixel must be WorldCover tree, shrub, grass or cropland; this covers 46% of the bounding box. Water, built-up land and bare rock are no data, because VHI was only ever evaluated on vegetation.
- **Reference:** the per-pixel min/max come from all training years (s17).
  - For 2021–2022 this is exactly the point-table reference.
  - For training years it includes the mapped year itself, so 2014–2020 and 2023–2026 maps do not equal the leave-one-year-out point features. This is the standard operational choice for VHI maps.
  - The reference was computed block by block (512 px) and cached in `data/ref/`. The Earth Engine asset exports (s17) were queued but never ran (see quota below).

### Checks
- **Maps against the point table, 2021 and 2022:**
  - 98,581 and 102,920 point-months are valid in both.
  - |map − table| has median 0.24, 99th percentile 0.50 and maximum 0.7, which is integer rounding of the map and of the int16 reference.
  - The same pixels are valid in both: 0 point-months valid in only one of them.
- **Grid:** pixel corners sit at 15 m (mod 30), so it is the Landsat grid with no resampling.
- **COG:** layout COG, internal overviews 2/4/8/16, embedded colour tables readable.
- **Seasonal agreement:** province-mean seasonal VHI (vegetation pixels) against seasonal SPEI-3 gives r = 0.83 over all 13 years and 0.86 over training years (`outputs/tables/season_vhi_spei.csv`).
  - The lowest VHI seasons are 2014, 2017, 2021 and 2025 (VHI 28–33). Three of them are the driest SPEI-3 seasons (−1.0 to −1.5); 2014 is only mildly dry (−0.44).
  - The wet seasons 2023 and 2026 have the highest VHI (69–71).
  - 2022 is the outlier, with VHI 31 against SPEI-3 −0.16.
- **QGIS check (QGIS 4.2.3, Tue 24 Nov):** 8 sample maps (seasonal and monthly VHI, SPEI-3/6 values and classes) opened through PyQGIS. All are valid, with the right CRS, no-data value and overviews.
  - The check found that the VHI and SPEI value `.qml` files were invalid XML, because of an unescaped `<` in labels such as "severe (VHI < 20)". QGIS ignored them and fell back to the embedded colour table.
  - Fixed in `s18_maps.qml()` by escaping the labels. All 400 `.qml` files were regenerated and parse as XML, and all 8 samples now load with their styles.
  - The rendered maps were inspected: at full zoom they show fields and centre pivots, and the dam lake and the city are masked.
- **QGIS project:** `outputs/maps/corak_maps.qgz` (built by `s21_qgis_project.py` with QGIS's own Python). It uses relative paths and has 55 layers:
  - OpenStreetMap base map;
  - seasonal VHI and SPEI-3 season classes for every year;
  - monthly VHI and SPEI-3 classes for the test years 2021 and 2022.

### Monthly scene seams (found on day 4)
- **What they look like:** straight-edged blocks in monthly maps. In May 2021 a parallelogram is "severe" while its neighbours are "none".
- **The thermal half carries them:**
  - Across the May 2021 seam, VCI stays at 20–35 while TCI drops from about 100 in the west to about −10 in the east.
  - The number of clear scenes also changes there (1 to 3 per month).
- **Cause:** TOA surface temperature has no atmospheric correction and varies with the acquisition date within the month. So each Landsat path carries its own bias, which does not cancel against the per-pixel reference.
- **Consequences:**
  - Monthly 30 m VHI maps are reliable as province-level signals, but within-month spatial contrasts partly reflect acquisition dates.
  - The seasonal mean damps the seams, and the seasonal maps are the product the evidence supports (r = 0.86 between years).
  - The monthly maps stay as the scored, unchanged Kogan baseline.
- **Possible fix:** correct each scene's LST before compositing, for example against ERA5-Land air temperature at the acquisition time. This would change the VHI definition, so it could only be evaluated in training-year CV.

### Seam fix tried: per-scene air-temperature correction (Thu 26 Nov) — not adopted
- **Pilot (May 2021):** the western path was imaged on cool days and the eastern path on a hot day.
  - Western path, 7 and 23 May: ERA5-Land 2 m air temperature at overpass −4 to −6 °C against the month's 08 UTC mean.
  - Eastern path, 16 May: +3 to +4 °C.
  - That roughly 10 °C gap matches the LST jump across the seam.
- **Correction (`s08c_lst_corrected.py`), fixed before any evaluation, with no fitted parameter:**
  - For each scene, LST_corr = LST_TOA − dTa, where dTa = ERA5-Land T2m at the overpass hour minus that month's mean T2m at 08 UTC, resampled bilinearly. Lakes take the scene's provincial mean dTa.
  - Then the monthly median, as before.
  - Masks and scene counts are identical to `lsttoa_*` in all 13 years (checked): the same valid pixel-months.
- **Features:** `s10_indices.py corr` writes `features_corr.csv.gz`. The scoring scripts read it with `CORAK_FEATURES=features_corr.csv.gz`, and s15 outputs get the tag `_lstcorr`.
- **Adoption rule (fixed before results; separate from the s15 model pass rule):** adopt the corrected LST (VHI definition and maps) if, in Model A's 11-fold training-year CV, VHI tuned's mean macro F1 rises by at least 0.01 AND is higher in at least 6 of 11 folds. Test years are not used.
- **Results, training cells × training years (`lst_correction_eval.txt`, `A_v2_lstcorr_cv_*`):**

  | Check | Original LST | Corrected LST |
  |---|---|---|
  | Year-months where TCI follows the overpass weather (r(TCI, dTa) < −0.5 across cells) | 27 of 76 | 5 of 76 |
  | Median r(TCI, dTa) | −0.36 | +0.13 |
  | VHI vs SPEI-3, cell-month r overall | 0.526 | 0.552 |
  | VHI vs SPEI-3, within-month r | 0.010 | 0.041 |
  | CV macro F1, VHI tuned (deciding) | 0.302 | 0.293 (higher in 5/11 folds) |
  | CV macro F1, VHI Kogan | 0.285 | 0.284 |
  | CV macro F1, best model (C1) | 0.290 | 0.297; no candidate passes the s15 rule |

- **Direct seam check, May 2021 (no labels used):** points within 5 km of the path edge (n = 6,568).
  - TCI jumps by −34.4 across the edge (east minus west) with the original LST, and by +9.0 with the corrected LST.
  - VCI is flat across the edge (−0.6).
  - So the correction removes most of the seam but overshoots, consistent with the median r(TCI, dTa) of +0.13: k = 1 is a little too strong. k was not tuned, by design.
- **Seasonal agreement, training cells × training years:**

  | Scale | Original LST | Corrected LST |
  |---|---|---|
  | Between years (year means) | r = 0.853 | r = 0.810 |
  | Per cell and season | r = 0.735 | r = 0.715 |

  The correction slightly weakens the scale at which VHI works best.
- **Decision:**
  - The scored VHI baseline and the VHI definition stay as they are. The correction fails the adoption rule: VHI tuned falls by 0.009 and is higher in only 5/11 folds. The models move within noise.
  - Seam-corrected maps were not built. Monthly maps would lose most of their seams, but the seasonal maps (the main product) would agree slightly less with SPEI-3.
  - Five year-months still show r(TCI, dTa) < −0.5 after correction (for example June 2026 −0.75, October 2019 −0.64).
  - `s08c`, `features_corr.csv.gz` and the `_lstcorr` tables are kept as the record of this check.
- **Interpretation (a hypothesis, not tested further):** removing most of the date-driven part of TCI did not improve within-month class agreement (r 0.010 to 0.041). This is consistent with the day-3 view that the label scale (5 km SPEI-3 against 30 m vegetation) is the main limit. But only this one correction (k = 1, 11 km ERA5-Land, residual seams) was tried.

### Earth Engine quota (Tue 24 Nov)
- **Restricted Mode:** the project used up the Community tier's 150 EECU-hours for November.
  - Concurrency is reduced and batch exports queue indefinitely.
  - The quota resets on 1 December, after the deadline.
- **Decision (user):** stay restricted, build all maps locally, and drop the Earth Engine App. Delivery is COG files for QGIS/ArcGIS.
- **Costs of working restricted:**
  - Monthly maps took about 75 s each.
  - One request hung for 25 minutes. Requests now have a 5-minute deadline and are retried.

## Known risks to check

- **2025 spring frost: confirmed, small and short.**
  - **Event:** blossoms were killed by frost on 10–12 April 2025 and Malatya's apricot harvest collapsed. Sources: Daily Sabah and FreshPlaza (2025 reports).
  - **Check (Thu 26 Nov), training cells and training years, cell-months:**
    - VHI and NDVI z were each regressed on SPEI-3 per month and land-cover group, with each year left out of its own fit.
    - Mean NDVI z residual for trees (WorldCover 10) in 2025: −1.04 in April and −0.83 in May, the 2nd-lowest of 11 years. Cropland: −0.34 and +0.14. Grass/shrub: −0.37 and +0.20.
    - The tree-minus-crop gap is −0.70 (April) and −0.97 (May), the most negative of all 11 years. The next worst May gap is −0.55, in 2015.
    - Trees are back to normal from June. VHI shows the same pattern: tree residual −18.6 in May against +0.7 for cropland.
  - **Effect:** tree/shrub is about 5% of pixel-months, so few cell-month votes can change. No change to the pipeline, because no model was frozen. Frost-damaged trees in April–May 2025 will look like drought in the VHI maps; mention this when showing 2025.
- **February 2023 earthquakes: no step change found at the sample points.**
  - **Check (Thu 26 Nov):** summer (June–August) NDVI, 2023–2026 mean minus 2014–2020 mean, for 14,779 points.
  - **Drops above 0.15:** 1.15% of points. The placebo comparison (2018–20 against 2014–17, before the earthquakes) gives 0.83%.
  - **The largest cluster is the Karakaya reservoir shoreline** north of the city, not earthquake damage. NDVI there goes below 0 in high-water years such as 2019, 2024 and 2026.
  - **Away from water, the drops are gradual:** for 38 points within 15 km of the city, the largest one-year fall is spread over 2017–2026, and only 2 points have it in 2023.
  - **Water pixel-months (NDVI < 0):** 0.18% of pixel-months, with a median VHI of 50, so they are not read as drought.
    - Dropping them changes the VHI Kogan class of 27 of 48,035 scored cell-months: 24 train, 3 spatial test, none in the temporal or strict test sets.
  - **Maps:** the vegetation mask is WorldCover 2021, so shoreline pixels that flood in other years stay in the maps.
- **CHIRPS rain gauges.** CHIRPS uses few gauges in eastern Türkiye. TerraClimate agreement (r = 0.84) is the current safeguard.

## Phase 2 (declared Sun 29 Nov 2026, before any validation data was downloaded)

Schedule: `docs/plan_phase2.md`. All of V1–V3 and D1–D3 below were declared together. Only availability checks had been done at that point; no yield, soil-moisture or deep-learning numbers had been seen.

### General rules
- **Test years in V1–V3:**
  - **V1 and V2 include 2021–22.** They fit no model, select no feature and score nothing against the SPEI-3 classes. They compare existing indices with an external variable.
  - **D1–D3 are declared here, before V1–V3 run.** So no validation result can feed back into a candidate.
  - **V2's within-month figure uses training years and training cells only.** That keeps it comparable with the 0.010 in `vhi_spei_agreement.txt`.
- **Interval method:** 95% intervals come from a bootstrap over years. This resamples years, keeping all units of a year together, with 2,000 draws and seed 0. Districts and cells in the same year are not independent.
- **Outputs:** `outputs/tables/validation_V*.csv` and `.txt`, with results logged below with dates.

### V1: VHI against district crop yields
**Data:**
- **Yields:** TÜİK Bitkisel Üretim İstatistikleri (MEDAS `kn=92`), at district (ilçe) level for Malatya's 13 districts.
  - **Crops:** wheat and barley.
  - **Measures:** production (t) and harvested area (da), giving yield in kg/da.
  - **Dry versus irrigated:** use dry (kuru) yields if MEDAS splits kuru/sulu at district level; otherwise use totals, and say so.
  - **Years:** 2014–2025, or 2014–2024 if 2025 is not yet final.
- **District polygons:** geoBoundaries TUR ADM2 (gbOpen, OSM-derived, ODbL, boundary year 2021). Checked 29 Nov: Malatya's 13 districts are present by name and cover 12,245 of the province's 12,251 km².
  - Districts are selected by their overlap with the AOI, not by name, because one name (Kale) also occurs in another province.
  - The 13 names equal TÜİK's MEDAS district names exactly. `s23` asserts this.

**Satellite predictor:**
- **Points:** per district-year, the mean of point-month VHI (`VHI_clip`, from `features.csv.gz`) over cropland sample points (WorldCover 40) not flagged `irrigated_proxy`. That is 1,923 points.
  - For a training year, VHI uses the leave-one-year-out climatology; for a test year, the training climatology. Every year's anomaly is therefore built the same way.
- **Primary window: April–June.** Winter wheat and barley in Malatya fill grain in May–June and are harvested in late June–July. July–October is after harvest, where VHI sees stubble and fallow.
- **Secondary window:** April–October, the full season. It is reported, but no claim is made from it.
- **Minimum sample:** a district-year needs ≥ 20 points with valid VHI in the window; otherwise it is dropped.

**Climate comparator:** the mean SPEI-3 over the same points' cells and the same months. This weights cells by cropland.

**Yield anomaly:**
- Fit an OLS linear trend over years for each district and crop.
- The anomaly is (yield − trend) / trend, in percent.
- Districts with fewer than 8 years of data are dropped.

**Statistics:**
- **Pooled within-district correlation.** Predictors are z-scored over years inside each district, then Pearson and Spearman r are computed across all district-years.
- **Partial correlation of VHI with the yield anomaly, controlling for SPEI-3.** This is the "independent signal" question.
- **Paired difference:** r_VHI − r_SPEI, from the same bootstrap draws.

**Declared outcomes (primary: wheat, April–June):**
1. **VHI tracks yield** if r_VHI > 0 and its 95% interval excludes 0.
2. **VHI is at least as good as SPEI-3** if the lower bound of the difference r_VHI − r_SPEI is above −0.10. **Better** if that bound is above 0.
3. **VHI carries a signal independent of SPEI-3** if the partial r is above 0 and its interval excludes 0.

Barley is a secondary check under the same rules.

**Apricot (descriptive only, no claim):**
- **Measure:** yield in kg per fruit-bearing tree. The predictor is April–May VHI at tree points (WorldCover 10).
- **Frost years:** 2014 and 2025 are flagged frost years. Results are shown with and without them.

**Fallbacks:**
- If district data do not exist for a crop, use the province totals (n = 12 years), reporting r only, with no claim.
- If MEDAS cannot be exported, the user downloads the table by hand and the script reads that file.

### V2: VHI against ERA5-Land soil moisture
**Data:**
- **Source:** ERA5-Land monthly (`ECMWF/ERA5_LAND/MONTHLY_AGGR` in Earth Engine), layers 1 (0–7 cm) and 2 (7–28 cm).
- **Root-zone value:** the depth-weighted mean of the two layers, weighted 7 : 21.
- **Grid:** 1991-01 to 2026-09, bilinearly resampled onto the CHIRPS cell grid, exactly as `s02` does for temperature.
- **Anomaly:** SM z, standardized per cell and calendar month against 1991–2020.
- **Cost:** a single month is pulled first to measure the EECU cost.

**Comparisons (cell-month VHI mean as in `s14`, training years × training cells):**
1. **Cell-month r:** r(VHI, SM z), next to r(VHI, SPEI-3) = 0.526.
2. **Season means per year:** r over the 11 training years, next to 0.858.
3. **Within-month between-cell r:** month-demeaned VHI against month-demeaned SM z, as in `s14`. It is computed next to r(VHI, SPEI-3) = 0.010 and next to r(SPEI-3, SM z) of the same kind.

**Caveats, declared before the result:**
- ERA5-Land soil moisture is about 0.1°, coarser than the 0.05° label cells, so its within-month spatial variance is smoothed.
- It is driven by the same ERA5-Land meteorology as the label's PET, so it is not fully independent of SPEI-3.
- It has no irrigation.

**Declared reading of comparison 3:**
- **The label is the limit** if within-month r(VHI, SM z) ≥ 0.20 while r(SPEI-3, SM z) is < 0.20. Soil moisture then sees cell differences that VHI shares but the SPEI-3 label lacks.
- **Inconclusive** if both are < 0.20. Because of the caveats, this does not show that VHI is at fault.

The test years are also reported for 1 and 2, separately and descriptively.

### V3: was 2022 a carry-over year? (descriptive)
**Question:** were soil moisture and longer SPEI windows still in deficit in spring–summer 2022, when VHI was stressed but SPEI-3 was near-normal?

**Inputs:**
- **Soil moisture:** province-mean root-zone SM z for March–August 2022, set against 2021 and against the training-year distribution of the same months.
- **SPEI-6 and SPEI-12:** for April–August 2022, computed with the `s03` method on the 1991–2020 reference. No test-year value enters a fit.

**Declared reading for April–June 2022:**
- **Supported** if root-zone SM z < −0.5 and SPEI-12 < −0.5, while SPEI-3 ≥ −0.5.
- **Not supported** if SM z ≥ 0.
- **Inconclusive** otherwise.

Test years are looked at here, but nothing is fitted or tuned on them.

### Deep-learning candidates (same CV, references and pass rule as v2)
**Shared rules:**
- **Folds:** Model A's 11 leave-one-year-out folds over the training years and training cells, identical to `s15_models.py`.
- **Inputs:** each sample is a sequence from April up to month t, so it carries what the `_lag1` columns did. The features are C1's: the Landsat `_z` anomalies, VCI, TCI, `VHI_clip`, elevation and land cover. The sequence replaces the `_lag1` columns.
- **Loss:** class-weighted cross-entropy for the four SPEI-3 classes.
- **Training:** fixed hyperparameters with no tuning on held-out years; 20 epochs; Adam at lr 1e-3; 3 seeds, with softmax outputs averaged.
- **Scoring:** through `s13_eval.py`. Per-pixel predictions are combined by majority vote per cell-month.
- **References:** the same as v2. The best reference is VHI tuned at 0.302, and the reference scores must reproduce exactly.
- **Pass rule:** mean CV macro F1 ≥ best reference + 0.03, and better in at least 2/3 of folds. Only a passing candidate is scored, **once**, on the 2021–22 test sets.

**D1: per-pixel GRU.** One GRU layer with hidden size 32 and dropout 0.2, then a linear output, applied to each pixel's monthly sequence.

**D2: per-cell GRU.**
- **Input:** each cell-month's 10th, 50th and 90th percentiles of `NDVI_z`, `LST_TOA_z`, VCI and TCI over the cell's pixels. That gives 12 values per month, plus the share of valid pixels.
- **Model:** a GRU with hidden size 16.
- **Output:** the cell-month class is predicted directly, with no vote.

**D3: patch CNN (optional).**
- **Input:** a small encoder–classifier on VHI patches the size of a climate cell (about 60×60 at 90 m).
- **Leakage problem:** LOYO patches need VHI references rebuilt with the left-out year excluded.
- **Go/no-go, Tue 8 Dec:** go only if the EE cost of one month's chips, scaled to all 76 training year-months, is ≤ 60 EECU-h. Otherwise drop D3 and record why.

**Kill date: end of Wed 9 Dec.** A candidate that has not run by then is reported as not run.

### Addendum (Sun 29 Nov, same day, before any validation or deep-learning data was seen)
Added after a review of the declarations above. No outcome data existed when it was written.

**Availability, not yet confirmed:**
- **District yields:** MEDAS `kn=92` lists "Tahıllar ve diğer bitkisel ürünler" and a "(Kuru / Sulu)" table group. Its level (Düzey) tab could not be opened before an indicator was selected, so district-level availability, 2025 data and the terms of use are **unconfirmed**. This is checked first on Mon 30 Nov, and the V1 fallbacks above apply.

**V1:**
- **Window.** The April–June window rests on an **assumed** crop calendar: winter cereals sown in autumn and harvested late June–July. It is to be checked against a Malatya source (TÜİK or Tarım ve Orman İl Müdürlüğü) before V1 runs. If the source shows harvest is mostly done by mid-June, the window becomes April–May, recorded here before the run.
- **Outcome 2 now has three readings,** because with about 12 bootstrap years its interval will be wide:
  - lower bound > −0.10: "at least as good"
  - upper bound < 0: "worse"
  - otherwise: "inconclusive"
- **Unit of analysis:** all district-years feed one pooled correlation. The interval comes only from resampling years.

**V2 and V3, soil layers:**
- Layers 1–2 (0–28 cm) mostly follow recent rain. A carry-over signal would sit deeper.
- So V2 and V3 also pull **layers 3 (28–100 cm) and 4 (100–289 cm)**. Each layer gets its own z-anomaly, as above.
- **V3's declared reading is amended:**
  - **Supported** if the 28–100 cm or the 100–289 cm layer has a province-mean z < −0.5 in April–June 2022 and SPEI-12 < −0.5, while SPEI-3 ≥ −0.5.
  - **Not supported** if all four layers have z ≥ 0.
  - **Inconclusive** otherwise.
- V2's primary result stays the 0–28 cm root-zone value. The deeper layers are reported next to it.

**Deep learning:**
- **Months.** `features.csv.gz` has April–October only, with no March rows, so sequences start in **April**.
  - In April, the `_lag1` columns are missing in C1 too, so the two start from the same information.
- **Cloud-gap months.** Missing pixel-months make up 10.8% of April, 3.8% of May, 0–1.9% in June–September and 4.6% of October.
  - In D1 and D2, a missing month gets its inputs set to 0 (the anomaly mean) plus a binary "missing" input per time step.
  - A sample is scored only if its target month t itself is valid. That is the same rule as the rows `s13` scores (valid VHI).
- **D2 scoring.** D2 predicts per cell-month. It is scored on exactly the cell-months that the references are scored on: ≥ 5 valid pixels, as in `s13`. Its cell-month class goes straight into the same metric code.

### V1 data availability (Sun 29 Nov, checked before any correlation was computed)
- **District yields exist.** MEDAS `kn=92` → "Tahıllar ve diğer bitkisel ürünler" → İlçe Düzeyi → Malatya lists all 13 districts, with 2025 already published.
  - **Exported (CSV):** harvested area, production and yield for durum wheat, other wheat and barley ("Arpa (Diğer)"), 2014–2025. File: `data/validation/raw/tuik_medas_kn92_*.csv`, kept local.
  - **Malting barley:** MEDAS has no rows for Malatya.
  - **Wheat** = durum + other wheat; yield = summed production / summed area.
  - **Check:** TÜİK's published yield equals production / area within 0.5 kg/da, over 466 rows.
- **Dry versus irrigated:** the "(Kuru / Sulu)" table group has a Kuru/Sulu breakdown for the same crops. Exported at district level on Mon 30 Nov (see below). Per the declaration, V1's primary result uses dry yields.
- **Apricot yields** (Meyveler table): exported on Mon 30 Nov (see below).
- **Crop calendar:**
  - The year's first wheat harvest in Malatya was reported on 5 June 2024 in Yazıhan, a low district (benguturk.com and haberler.com, 5 June 2024). Harvest then runs through June–July.
  - This does not meet the "mostly done by mid-June" trigger, so the **April–June window stays**.
- **Satellite side (`s23_validation_data.py`):**
  - The district polygons are 94–100% inside the province.
  - **Rainfed cropland points per district:** Doğanyol has 4, Kale 11 and Pütürge 13, so these three fail the ≥ 20 rule. The other 10 have 77–337 each.
  - V1 therefore has **10 districts × 12 years = 120 district-years**.
  - Tree points for the apricot check: 16–220 per district, with Pütürge the largest at 220.

### V1 choices fixed after the yields were exported but before any correlation (Sun 29 Nov)
**The yield values have been seen.** The MEDAS export was read in full while it was being saved. Any V1 choice below is therefore made after seeing the yields, but before any VHI–yield or SPEI–yield number was computed.

- **Point validity:** a point enters a district-year window if it has valid VHI in at least:
  - 2 of 3 months for April–June;
  - 2 of 2 for April–May;
  - 4 of 7 for April–October, the same rule as the seasonal maps.
- **SPEI-3 months:** SPEI-3 is averaged over all months of the window at each valid point, not only the months with valid VHI.
  - The climate comparator should not inherit satellite cloud gaps.
  - SPEI-3 has no gaps.
- **Yield series quirks: no exclusions.** Some districts show repeated identical values and step changes in harvested area, e.g. Akçadağ wheat area in 2024 and Yeşilyurt in 2022.
  - The detrending is unchanged and no district-year is excluded for this.
  - Any robustness check that drops such district-years is labelled exploratory.

### Exports and V1 mechanics fixed on Mon 30 Nov, before any correlation
**What was exported (MEDAS `kn=92`, district level, 2014–2025, files in `data/validation/raw/`, kept local):**
- **Kuru/Sulu table:** sown area, harvested area, yield and production for durum wheat, other wheat and barley ("Arpa (Diğer)"), split into dry (kuru) and irrigated (sulu). The saved file's SHA-256 equals that of the page's export text.
- **Apricot (Kayısı):** bearing and non-bearing trees, orchard area, production and yield (kg per bearing tree). SHA-256 checked the same way.
- **Checks (`s23_validation_data.py`):**
  - Dry + irrigated (blank = 0) equals the 29 Nov totals exactly, for harvested area and production, in all 466 district-year-crops.
  - TÜİK's yield column equals production / harvested area within 0.5 kg/da (1,272 rows).
  - Apricot production / bearing trees equals TÜİK's yield within 0.5 kg per tree (156 rows).
- **The dry and apricot yields have been seen in full** while saving them. Every choice below is made after that, but before any VHI–yield or SPEI–yield number was computed.

**V1 data choices:**
- **Primary: dry (kuru) wheat yield, April–June,** as declared. Dry barley is the secondary check. Totals (dry + irrigated) are reported next to them but are not primary. Irrigated yields are not analysed, because the VHI points exclude irrigated land.
- **Yield definition stays production / harvested area.** Some dry years have harvested < sown area (e.g. 2014), so failed fields drop out of the yield. A sown-area yield (production / sown area) is reported as **exploratory** only.
- **No new filters.** No minimum-area rule, although some dry areas are small. District-years drop only by the declared rules: ≥ 20 points, ≥ 8 years of yield.
- **Years: 2014–2025.** The predictor file also has 2026, which has no yield. It is left out of every fit, z-score and correlation.

**V1 statistics, stated exactly:**
1. **Detrending:** per district, OLS trend of yield on year over its 2014–2025 values. Anomaly = (yield − trend) / trend × 100. Fitted **once**, not per bootstrap draw.
2. **Predictors:** VHI and SPEI-3 are z-scored over 2014–2025 within each district, **once**. The yield anomaly is not z-scored; it is already relative to the district's own trend.
3. **Sample:** the district-years with a yield anomaly, VHI and SPEI-3 all present. VHI, SPEI-3 and partial correlations use exactly this same set.
4. **Statistics on a sample:**
   - Pearson r (primary, used for the declared outcomes) and Spearman r (reported).
   - Partial r of VHI with the yield anomaly given SPEI-3: the Pearson r between the residuals of each, regressed with an intercept on SPEI-3 z across all district-years.
   - The difference r_VHI − r_SPEI (Pearson).
5. **Bootstrap:** 2,000 draws, seed 0.
   - Each draw resamples the 12 years with replacement and keeps every district-year of a drawn year together.
   - All statistics are recomputed on the same draw. The 95% interval is the 2.5th–97.5th percentile.
   - A draw where a statistic is undefined (constant input) is dropped for that statistic, and the count is reported.

**Apricot (descriptive, no claim):**
- **Districts:** those with ≥ 20 tree points in the April–May window.
- **With frost years:** the trend is fitted over all 12 years.
- **Without frost years:** 2014 and 2025 are removed first, and the trend is fitted over the remaining 10 years.

**Earth Engine log, Mon 30 Nov:**
- `ee.data.listOperations` listed 9 operations, all SUCCEEDED. No stale `s17` export was queued, so there was nothing to cancel.
- The project was still in restricted mode, since the quota resets on 1 Dec. Even so, the ERA5-Land soil-moisture pull (`s23_soil_moisture.py`) ran that day as small interactive `computePixels` requests, about 1 s per month, instead of waiting.
- The result is `data/climate/soil_moisture_monthly.nc`: layers 1–4 and the 0–28 cm root zone, 1991-01 to 2026-09, on the 0.05° grid, with no gaps. The file is kept local, since `*.nc` is gitignored.
- The December reset and its 150 EECU-h budget can't be checked until 1 Dec.

### V1 result (run once, Mon 30 Nov; `s24_validation.py`, `outputs/tables/validation_V1.txt`)
**Self-test first:** the statistics were checked on synthetic data before the real run:
- exact r = 1;
- partial r equals the closed form;
- an SPEI-only anomaly gives partial r ≈ 0;
- a linear series detrends to 0;
- on 40 pure-noise datasets, the 95% interval covered r = 0 in 38 of them.

  The first version of the noise check asserted on a single noise draw. That draw failed by chance (r = −0.13, interval just excluding 0), so it was replaced by this coverage check, still before the real run.

**Primary: dry wheat, April–June, Pearson r. n = 120 (10 districts × 12 years, 2014–2025).**

| Statistic | Value [95% CI] | Declared reading |
|---|---|---|
| r(VHI, yield anomaly) | +0.47 [+0.09, +0.64] | **1. VHI tracks yield: yes by the declared rule, thin margin** (see the coverage check below) |
| r(SPEI-3, yield anomaly) | +0.50 [+0.08, +0.71] | |
| r_VHI − r_SPEI | −0.03 [−0.30, +0.32] | **2. versus SPEI-3: inconclusive** (lower bound < −0.10, upper bound > 0) |
| partial r(VHI given SPEI-3) | +0.23 [−0.05, +0.55] | **3. independent signal: not shown** (interval includes 0) |

**Coverage check, run after the result (simulation only; the method and result are unchanged):**
- **Why:** the 38/40 self-test used noise that was independent across district-years. In the real data, year means explain most of the variance: 61% of the yield anomaly, 87% of VHI z and 96% of SPEI-3 z.
- **The check:** synthetic data with the same layout (10 districts × 12 years) and independent year shocks shared by all districts, so the true r is 0.
- **Result:** the 95% year-block interval excluded 0 in 7.5% of 200 datasets when year shocks were half the variance, and 11.0% when they were 80%. The nominal rate is 5%.
- **So:** with only 12 year-blocks, the percentile interval is somewhat too narrow. Reading 1's lower bound of +0.09 should be read with that in mind.

**What this means:**
- Spring VHI over rainfed cropland tracks district wheat yields. The point estimates for VHI and SPEI-3 are similar, 0.47 against 0.50.
- The interval of their difference, −0.30 to +0.32, is far too wide to call either one better: the reading is inconclusive.
- They cannot show that VHI adds information beyond SPEI-3 either.
- This is the first check of VHI against an outcome measured outside the climate data. It supports VHI as a drought signal. It does not settle the VHI–SPEI-3 disagreement seen in Phase 1.

**Secondary and non-primary rows** (same rules, no separate claim):
- **Dry barley, April–June:** r_VHI +0.44 [+0.14, +0.62]; r_SPEI +0.58 [+0.23, +0.76]; difference −0.14 [−0.39, +0.16], so inconclusive; partial +0.12 [−0.09, +0.42].
- **Total (dry + irrigated) wheat and barley:** the same pattern. Wheat r_VHI +0.42; barley +0.44.
- **April–October window (no claim, as declared):**
  - dry wheat: r_VHI +0.54; r_SPEI +0.40; partial +0.41 [+0.18, +0.57];
  - dry barley: partial +0.36 [+0.15, +0.58].

  The full-season VHI looks *more* yield-related than spring VHI, and more independent of SPEI-3. This window was declared secondary and includes post-harvest months, so it is recorded as a hypothesis for later work, not a result.
- **Exploratory, yield = production / sown area (dry wheat):** r_VHI +0.52; r_SPEI +0.50; partial +0.30 [+0.01, +0.61]. Exploratory only.

**Apricot (descriptive, no claim):** April–May VHI at tree points against kg per bearing tree, 11 districts.
- **With the frost years:** r_VHI +0.41 [+0.05, +0.65]; r_SPEI −0.01.
- **Without 2014 and 2025:** r_VHI +0.12 [−0.18, +0.39]; r_SPEI −0.33 [−0.53, −0.05].
- **Reading:** the VHI link comes from the two frost years, when yields fell to near zero. In the other years, spring SPEI-3 is *negatively* related to apricot yield. This is descriptive and is not interpreted further.

**Data limits:**
- 12 years.
- One pooled correlation, with a year-block bootstrap.
- District yields are TÜİK estimates. Some series repeat values.
- Three districts were dropped for having too few rainfed points.

### V2 and V3 mechanics fixed on Tue 1 Dec, before any soil-moisture comparison
**State when this was written:**
- The soil-moisture file had only been checked for shape, gaps and value ranges.
- No soil-moisture anomaly or correlation had been computed.
- The Earth Engine quota had reset: the restricted-mode warning was gone on 1 Dec.

**Soil-moisture anomalies:**
- Computed per layer (1, 2, 3, 4) and for the 0–28 cm root zone.
- z per cell and calendar month against 1991–2020, using the mean and SD (ddof 1) of that cell's month.
- `soil_moisture_monthly.nc` uses exactly the same lat, lon and time axes as `spei3.nc`, which was checked, so cells are indexed the same way as in `s14`.

**V2 rows:**
- The same cell-month VHI means as `s14`: `load_rows()`, `set == "train"`, mean of `VHI_clip` per cell-month. Training years × training cells, n = 33,874.
- r(VHI, SPEI-3) on these rows must reproduce 0.526. This is asserted in the script.
- Every soil-moisture comparison uses these same rows.

**V2 statistics:**
1. **Cell-month r:** Pearson r(VHI, SM z), pooled.
2. **Season means per year:** the mean over each training year's cell-months, as in `s14`, then r over the 11 years.
3. **Within-month between-cell r:** VHI, SPEI-3 and SM z are each demeaned by year-month, as in `s14`. Then r(VHI, SM z) and r(SPEI-3, SM z).
- **Intervals:** 95% year-block bootstrap (2,000 draws, seed 0, percentile), per the general rule. V1's coverage check showed this interval is somewhat too narrow with few years.
- **Declared reading of comparison 3:** taken from the point estimates against the 0.20 threshold, as written.
- **Root zone and deeper layers:** the 0–28 cm root zone is primary. Layers 1–4 are reported next to it.
- **Test years:** the temporal-test rows (training cells × 2021–22) give comparison 1, plus each year's season means side by side. With 2 years, no correlation is computed.

**V3 province means:**
- The frac_in-weighted mean over the 597 cells that touch the province, per month, of SM z (each layer), SPEI-3, SPEI-6 and SPEI-12.
- SPEI-6 and SPEI-12 use `s03`'s `glo_spei` on the rolling 6- and 12-month sum of D = P − PET, with the 1991–2020 reference, exactly as `s16` does.

**"April–June 2022" in V3's reading** means the mean of the three monthly province means. The reading:
- **Supported** if the 28–100 cm or the 100–289 cm layer is < −0.5, SPEI-12 is < −0.5, and SPEI-3 is ≥ −0.5.
- **Not supported** if all four layers are ≥ 0.
- **Inconclusive** otherwise.

**V3 context, descriptive:**
- March–August 2022 and 2021, month by month.
- The same months' province-mean SM z in the training years: the minimum, median and maximum over those 11 years.

### V2 and V3 results (run once, Tue 1 Dec; `s24b_validation_sm.py`, `outputs/tables/validation_V2.txt`, `validation_V3.txt`)
**Checks before the real run:**
- The synthetic self-test passed. It checked the z-anomalies, the province weighting, the within-month invariance and the V3 reading rules.
- The real rows reproduced `s14` exactly: n = 33,874 and r(VHI, SPEI-3) = 0.526.

**V2, primary layer 0–28 cm. Training years × training cells. The reference column is VHI against SPEI-3 on the same rows.**

| Comparison | r(VHI, SM z) [95% CI] | Reference: r(VHI, SPEI-3) |
|---|---|---|
| 1. Cell-month | +0.509 [+0.359, +0.614] | 0.526 |
| 2. Season means, 11 years | +0.851 [+0.496, +0.951] | 0.858 |
| 3. Within-month, between cells | +0.084 [+0.006, +0.170] | 0.010 |
| 3. Within-month, SPEI-3 against SM z | +0.198 [+0.066, +0.319] | |

- **Declared reading of comparison 3: inconclusive.** Both point estimates are below 0.20. The SPEI-3 side is 0.198, just under the threshold.
- **What this means:**
  - Through time, soil moisture tells the same story as SPEI-3. VHI follows each about equally well (0.51 against 0.53 cell-month, 0.85 against 0.86 between years).
  - Between cells in the same month, VHI hardly ranks cells by soil moisture either (+0.08).
  - SPEI-3 and soil moisture agree only weakly with each other between cells (+0.20).
  - So V2 could not show that the label is the limit, and no more than that. As declared, this does not show that VHI is at fault either, because ERA5-Land is about 0.1° (smoothed), shares the label's meteorology and has no irrigation.
- **Other layers:**
  - Comparison 1: 0–7 cm +0.44, 7–28 cm +0.50, 28–100 cm +0.49, 100–289 cm +0.35.
  - Within-month r(VHI, SM z) is ≤ +0.11 at every depth, and every layer reads "inconclusive".
- **Test years** (descriptive, training cells × 2021–22): cell-month r(VHI, root-zone SM z) = +0.05, against r(VHI, SPEI-3) = +0.14 on the same rows.
- **August 2021 topsoil (0–7 cm) z = +5.45 is an artefact of a tiny SD, not a wet month.**
  - August topsoil moisture hardly varies: the 1991–2020 province mean is 0.159 m³/m³, with SD 0.004. 2021's 0.183 therefore becomes z ≈ 6.
  - CHIRPS rain that August was normal: 2.0 mm, against a mean of 1.5 mm and a maximum of 2.2 mm.
  - It affects only the 0–7 cm layer's 2021 test-year row and V3's August context, and is not interpreted.

  | Year | VHI | SPEI-3 | Root-zone SM z |
  |---|---|---|---|
  | 2021 | 28.3 | −1.45 | −0.65 |
  | 2022 | 29.8 | −0.13 | −0.59 |

  In 2022, VHI and soil moisture both show stress while SPEI-3 is near normal.

**V3, April–June 2022.** Province means, frac_in-weighted over 597 cells:

| Measure | 2022 | 2021 |
|---|---|---|
| SM z, 0–7 cm | −0.57 | −1.79 |
| SM z, 7–28 cm | −0.78 | −1.59 |
| SM z, 28–100 cm | −0.56 | −1.07 |
| SM z, 100–289 cm | −0.45 | −0.72 |
| SPEI-3 | +0.46 | −2.15 |
| SPEI-6 | +0.10 | −1.31 |
| SPEI-12 | −0.74 | −1.76 |

- **Declared reading: supported**, because the 28–100 cm layer is −0.56 < −0.5, SPEI-12 is −0.74 < −0.5, and SPEI-3 is +0.46 ≥ −0.5.
- **Against the training years:**
  - April–June VHI over training cells was 24.2 in 2022, lower than in 10 of the 11 training years; only 2014 was lower, at 22.6.
  - 28–100 cm SM z (−0.56) was below the training median (−0.07) but inside the range (−1.56 to +1.33). Three training years were drier: 2014, 2016 and 2018.
  - The root zone (−0.72) was lower than in 9 of the 11 training years.
- **The margins are thin:**
  - 28–100 cm is only 0.06 past the threshold, and 100–289 cm (−0.45) misses it.
  - SPEI-12 is driven by April (−1.49); May is −0.43 and June −0.30.
  - The shallow layers are just as dry as the deep one, so "carry-over" here means the whole soil column was still drier than normal after the 2021 drought, while the 3-month water balance had already recovered.
- **What this means:** the 2022 disagreement, VHI stressed while SPEI-3 called it normal, is consistent with a drought carry-over that SPEI-3 cannot see. This supports reading part of the VHI–SPEI-3 mismatch as a limit of the 3-month label, and it is a reason to note SPEI-12 or soil moisture as a future label. It is descriptive, from one year, and nothing was fitted on it.

### Checks after V2/V3, and a Phase 1 bug found (Tue 1 Dec)
**Soil-moisture placement is correct:**
- ERA5-Land monthly temperature, pulled through the same `GRID` as the soil moisture, correlates r = 0.85 with the stored `Tmean` (July 2020 and January 2021).
- Flipped north–south, it falls to 0.33 and 0.14.
- The 0.85 rather than about 1.0 led to the bug below.

**Bug in `s02`:**
- `t_month()` averages ERA5-Land `DAILY_AGGR` with `ImageCollection.mean()`. A composite's default projection is EPSG:4326 at 1°, so the following `.resample("bilinear")` interpolates from a ~1° grid, not from ERA5-Land's ~0.1°.
- **What it affects:** the stored Tmax, Tmin and Tmean, and through them the Hargreaves PET, are spatially smoothed. Tmean's mean east–west step is 0.105 °C, against 0.275 °C natively.
- **What it does not affect:** precipitation, which has no resample (checked: identical to a native-projection pull). The soil moisture (`MONTHLY_AGGR.first()`, a real image) and the satellite data are also unaffected.
- Restoring the projection (`setDefaultProjection(native)`) reproduces `MONTHLY_AGGR` exactly (r = 1.000).

**Effect on the labels** (`s02b_temperature_check.py`, `outputs/tables/check_temperature_smoothing.txt`; no existing file changed):
- SPEI-3 recomputed exactly as `s03`, with native temperatures, against the current labels, over all 53,730 labelled cell-months: r = 0.995, mean |diff| = 0.086.
- **Class agreement is 92.1%.** Every disagreement is one class apart.
- **Between-cell part:** the SD goes from 0.287 to 0.302, and its correlation with the current values is r = 0.917.
- **Mean PET is unchanged:** 1,069 mm a year.

**Status:** this is a known issue in the Phase 1 labels, and they have **not** been rebuilt. Rebuilding would change the labels behind every score so far, so the decision goes to the user and advisor.

### Sensitivity check with native-resolution temperatures (declared Tue 1 Dec, before it was run)
**User decision (1 Dec):** keep the current labels. Report the native-temperature labels as a **sensitivity check** next to them. No declared result and no reading is replaced.

**Native labels:** SPEI-3 from `s02b_temperature_check.py`, with the same class cut-offs, split and buffer cells. Saved as `data/climate/labels_native_cell_month.csv`; the current labels file is untouched.

**What is recomputed with them:** nothing else changes, including the VHI features, the points, the rows and the bootstrap settings.
1. **VHI baseline scores (`s14` method):** "always none" and VHI Kogan, on all four sets, scored with `s13`.
   - VHI tuned is left out, because its cut-offs were fitted to the current labels.
2. **VHI–SPEI-3 agreement on the `s14` training rows:**
   - cell-month r;
   - season means per year;
   - within-month r.
3. **V1, primary row (dry wheat, April–June):** r_SPEI, r_VHI − r_SPEI and partial r, with the district SPEI-3 rebuilt from the native labels over the same points and months.
4. **V2, root zone:** within-month r(SPEI-3, SM z), the only V2 statistic that uses SPEI-3.
5. **V3:** the province-mean SPEI-3 for April–June 2022.

**Not rerun:** the RF and XGBoost cross-validation (v2) and the maps. They are noted as not checked.

### Sensitivity check result (run once, Tue 1 Dec; `s24c_sensitivity_native.py`, `outputs/tables/sensitivity_native_labels.txt`)
**Guards:** every block first reproduced the current number with the current labels, and these were asserted: the baseline F1s, 0.526 / 0.858 / 0.010, the district predictors, V1's 0.47 / 0.50 and V2's 0.198.

| Result | Current labels | Native labels |
|---|---|---|
| VHI Kogan macro F1, temporal test | 0.242 | 0.242 |
| VHI Kogan macro F1, strict test | 0.274 | 0.276 |
| VHI Kogan macro F1, train | 0.349 | 0.345 |
| VHI–SPEI-3 r: cell-month | 0.526 | 0.520 |
| VHI–SPEI-3 r: season means | 0.858 | 0.851 |
| VHI–SPEI-3 r: within-month | 0.010 | 0.007 |
| V1 primary: r_VHI | +0.47 | +0.47 |
| V1 primary: r_SPEI | +0.50 | +0.50 |
| V1 primary: difference | −0.03 | −0.03 |
| V1 primary: partial r | +0.23 | +0.23 |
| V2 within-month r(SPEI-3, SM z) | **+0.198** [+0.066, +0.319] | **+0.240** [+0.128, +0.343] |
| V3 SPEI-3, April–June 2022 | +0.46 | +0.42 |

**Unchanged:** the baseline scores, the VHI–SPEI-3 agreement, every V1 reading and the V3 reading (still "supported"). The temperature bug does not affect these conclusions.

**V2 comparison 3 changes reading.**
- With native labels, SPEI-3 agrees with soil moisture between cells at +0.24 (≥ 0.20), while VHI stays at +0.08.
- The declared readings did not cover this case, so it reads **"neither declared reading"**.
- It points the opposite way to "the label is the limit": between cells, the native label agrees with soil moisture better than VHI does.
- **Caveat:** the native label's PET now uses ERA5-Land temperature at the same ~0.1° resolution as the ERA5-Land soil moisture. Part of this agreement is therefore shared meteorology, not independent evidence. This is the caveat declared before V2, and it is stronger here.
- With the current labels, the reading stays "inconclusive". Because the threshold falls between the two label versions, V2 comparison 3 is reported as **sensitive to the label construction**, and no conclusion is drawn from it either way.

**Not checked:** the RF and XGBoost cross-validation (v2), and the maps.


### D1/D2 dataset and training mechanics, fixed Thu 3 Dec before any deep-learning code ran
**State when this was written:** no sequence had been built, no network trained, and no deep-learning loss or score had been seen. The facts below come from reading `features.csv.gz` and `s15_models.py` only.

**A correction to the addendum.** The addendum said April's `_lag1` columns are missing in C1 too. That is wrong:
- `s10` computed `_lag1` before the March rows were dropped, so April's `_lag1` holds **March** values for 58% of pixels.
- At every later month, `_lag1` equals the previous month's `_z` exactly wherever both exist (max |diff| 0).
- **So:** to give D1 and D2 the information C1 had, as the shared rule intends ("the sequence replaces the `_lag1` columns"), each sequence gets a **March step**. It holds the five `_z` values from April's `_lag1` columns. VCI, TCI and `VHI_clip` do not exist for March and are always fill values there.
- Sequences therefore run from March to the target month t: 2 to 8 steps.

**D1 inputs.** The declared list is taken literally:
- **Per step (8):** `NDVI_z`, `EVI_z`, `SAVI_z`, `NDMI_z`, `LST_TOA_z`, VCI, TCI, `VHI_clip`.
- **Static, repeated at every step:** elevation, and land cover one-hot over the four WorldCover classes present (10, 20, 30, 40).
- **No cell means.** C1 in `s15` also had cell means (`ANOM + CELL`). They were not in the declared list, so D1 does not get them, and no variant with them is trained. D2 is the cell-level model.
- **Missing month** = VHI is NaN, as in `s13`. In those rows every input is NaN too (checked: 44,924 rows, none with any input), so nothing is dropped.

**D2 inputs, per cell-month step:**
- The 10th, 50th and 90th percentiles (numpy's default linear method) of `NDVI_z`, `LST_TOA_z`, VCI and TCI over the cell's pixels with a valid VHI.
- Valid share = valid pixels / all fixed pixels in the cell.
- A step is **missing** when the cell has no valid pixel that month.
- March step: percentiles of `NDVI_z` and `LST_TOA_z` from April's `_lag1`; VCI and TCI percentiles are fill values.

**Scaling and fill (both models), computed per fold:**
- Every continuous input is standardised with the mean and SD of the **fold's training rows only**: training cells, the other training years, valid steps. The held-out year never enters.
- Standardised values are clipped to [−5, 5]. VCI and TCI range from −725 to 1204, because the leave-one-year-out climatology puts a held-out year outside the others' range.
- **Fill:** a missing input is set to 0 after standardising, i.e. the fold's training mean. For the `_z` features this is close to the anomaly mean of the spec. For VCI, TCI and `VHI_clip` a raw 0 would mean extreme stress, so filling after standardising is the neutral choice.
- **Missing flag:** one binary input per step, 1 when the step is missing.

**Samples:**
- A sample is a target month t, April to October, whose own step is valid, with a label.
- October 2026 has features but no label (CHIRPS ends in September 2026), so it yields no sample.
- **D1 training samples:** exactly `s15`'s fit rows: at most 12 pixels per cell-month, drawn with seed 0 as `s15` does. The sequence of each comes from the full pixel record.
- **D1 scoring:** every valid pixel-month of the held-out year, majority vote per cell-month (`s13`). These are the same rows `s15` scored.
- **D2 training and scoring samples:** cell-months with ≥ 5 valid pixels (the `s13` rule). Training uses the training cells in the other training years.

**Training details the declaration left open:**
- D1: dropout 0.2 on the GRU output before the linear layer. A one-layer PyTorch GRU ignores its own dropout argument.
- D2: no dropout, as declared.
- Batch size 256, shuffled each epoch. The class weights in the cross-entropy are n / (4 · count per class) over the fold's training samples, as in C1.
- The model after epoch 20 is used: no early stopping.
- Seeds 0, 1 and 2, softmax averaged, class = argmax.
- The GRU runs forward only. The prediction for month t is read at step t, so no later month reaches it.

**Checks the dataset must pass before training:**
- The four references (always none, calendar, VHI Kogan, VHI tuned), recomputed from the sample table, equal `A_v2_cv_folds.csv` in every fold.
- D2's scored cell-months equal `n_cell_months` in `baseline_scores.csv` for every set.
- Step t−1 equals `_lag1` at t wherever both exist.

### D1/D2 dataset built (Thu 3 Dec; `s25_dl_dataset.py`, `outputs/tables/dl_dataset_check.txt`)
No network was trained and no label was used as an input.

**One rule added while building:** 15 April rows have only some of the five `_lag1` values. Their March step is treated as missing, in D1 and in D2's March percentiles. That is 15 of 175,877 pixel-years.

**Every declared check passed:**

| Check | Result |
|---|---|
| Four references × 11 folds against `A_v2_cv_folds.csv` | equal in macro F1 and QWK; VHI tuned mean 0.302 |
| D2 cell-months per set against `baseline_scores.csv` | equal: 33,642 / 6,216 / 6,916 / 1,261 |
| Step t−1 against `_lag1` at t (May–October) | 1,022,003 pixel-months, max diff 1.8e-6 (float32) |
| 2,000 random samples against the raw rows | every step up to t equal |
| October 2026 | no samples |

**Sizes:**
- **D1:** 175,877 pixel-years (13,529 pixels × 13 years) and 1,176,948 samples, of which 402,113 are `s15` fit rows. 96.6% of April–October steps are valid; 58.3% of March steps.
- **D2:** 7,059 cell-years and 48,035 samples.
- The file is `data/dl/corak_dl.npz` (46 MB, gitignored).

**Where training runs:** locally, on the M2 Air CPU. `torch` 2.15.0 was added to the venv.
- **Timing:** measured on random tensors of the fold sizes, before any real training. D1 takes 2.4 s per epoch and D2 0.2 s; on MPS they take 7.0 s and 0.9 s, so the CPU is faster.
- **Whole cross-validation:** 11 folds × 3 seeds × 20 epochs is about 30 minutes, so Colab is not needed. The planned Colab notebook was not built.

### D3 mechanics, fixed Thu 3 Dec after the go decision and before any D3 data was pulled
**Go/no-go** (`s26b_d3_probe.py`, `outputs/tables/d3_probe.txt`):
- One month of chips (July 2019, NDVI and LST, 30 m aggregated to 90 m, whole province) used 511 EECU-seconds as a batch export. Times 76 training year-months, that is 10.8 EECU-hours, against the 60 limit. **Decision: go.**
- The first probe attempt failed before computing anything: `reduceResolution` needs a default projection, which a composite lacks. Its "NO-GO" line came from that failed task and was not a measurement. The probe was fixed (`setDefaultProjection` to the 30 m grid) and rerun.
- The D1/D2 CV was running at the time. No D1/D2 score had been seen when this section was written.

**Data (`s26c_d3_data.py`):**
- **Source:** the `s17` monthly composites, for every season (2014–2026, April–October). NDVI is the median of the Landsat 8/9 L2 scenes, and LST the median of TOA band 10.
- **Grid:** aggregated from 30 m to 90 m by mean, on the grid with transform [90, 0, 15, 0, −90, 15]. Each 90 m pixel is exactly 3 × 3 pixels of the 30 m grid. Exported as one int16 asset per year, then read locally.
- **Vegetation mask:** a 90 m pixel counts as vegetation when at least 5 of its 9 30 m pixels are vegetation in `data/ref/vegmask.tif`. Other pixels are missing.

**VHI per fold, the leakage fix:**
- For fold y and calendar month m, the per-pixel NDVI and LST minimum and maximum come from the **other training years** only. At least 5 valid years are needed, as in `s17`.
- VCI = 100 (NDVI − min) / (max − min), and TCI = 100 (max − LST) / (max − min). VHI = (VCI + TCI) / 2, clipped to 0–100.
- If a test year is ever scored, its references use all 11 training years, as in `s10` and `s17`.

**Patches and samples:**
- **Patch:** 64 × 64 pixels at 90 m (5.76 km), centred on the climate cell's centre. That covers the 0.05° cell (about 5.6 × 4.3 km) plus a small margin.
- **Two channels:**
  - VHI, standardised with the mean and SD of the fold's training patches (valid pixels only), clipped to [−5, 5], with missing set to 0;
  - a valid-pixel mask.
- **Samples are D2's:** cell-months with ≥ 5 valid sample pixels, which is the `s13` scored set. Training uses the training cells in the other training years. The class is predicted per cell-month directly.
- **One month only:** D3 has no time sequence. It sees a single month's patch, as declared ("patch CNN").

**Model:**
- Three convolution blocks: 3 × 3 convolutions with 16, 32 and 64 channels, each followed by ReLU and 2 × 2 max-pooling.
- Then global average pooling, dropout 0.2 and a linear layer to 4 classes.
- **Training as D1/D2:** class-weighted cross-entropy, Adam at lr 1e-3, batch 256, 20 epochs, no augmentation, and seeds 0–2 with softmax averaged.
- The references are recomputed in the same folds and must equal `A_v2_cv_folds.csv`. The pass rule is the same.
- **Kill date: end of Wed 9 Dec**, as declared.

### D1 and D2 result (run once, Thu 3 Dec; `s26_dl_models.py`, `outputs/tables/D_cv_*.csv`, `D_cv_log.txt`)
**Before the run:**
- The synthetic self-test passed. A label read at step t was learned (macro F1 0.96). A label from step t+1 could not be (0.24, chance level). Changing later steps left the output at t unchanged.
- A smoke test with random labels ran end to end.
- The code was committed (`4ccd2f3`) before the run.
- **The run was started twice.** It was first started attached to the Claude session. After about 8.5 minutes it was stopped and restarted detached (`nohup` and `caffeinate`), so that it would survive the user logging out. Its log was overwritten before anyone had read it, so no fold result was seen before the restart. The reported numbers come from the second, complete run.

**Result, mean leave-one-year-out macro F1 / QWK over 11 folds:**

| Method | Macro F1 (SD) | QWK | Folds better than VHI tuned |
|---|---|---|---|
| VHI tuned (best reference) | 0.302 (0.048) | 0.224 | — |
| VHI Kogan | 0.285 (0.047) | 0.196 | 2 |
| **D1 per-pixel GRU** | **0.257 (0.075)** | 0.224 | 3 |
| **D2 per-cell GRU** | **0.256 (0.047)** | 0.179 | 1 |
| calendar | 0.246 (0.130) | 0.103 | 3 |
| always none | 0.205 (0.115) | 0 | 1 |
| *v2 C1 XGBoost, for comparison (`A_v2_cv_summary.csv`)* | *0.290* | *0.236* | *6* |

- The references equal `A_v2_cv_folds.csv` in all 11 folds, so the folds and rows are the same as v2.
- **Neither D1 nor D2 passes.** Both are below VHI tuned by about 0.045, against a required margin of +0.03 above it. So no test set is scored.
- **What the folds show:**
  - D1 is the most variable method (SD 0.075). It beats VHI tuned clearly in 2018 (0.39 against 0.23) and 2023 (0.34 against 0.26), and loses most in 2014–2015 and 2020.
  - D2 is steadier but never far above VHI.
  - Both deep models also score below the v2 XGBoost C1 (0.290).
- **What this means:** a sequence model over the season, per pixel or per cell, does not recover the cell-month SPEI-3 class better than the VHI threshold rule. This matches the Phase 1 conclusion that the limit is the label, not the learner. D1's QWK equals VHI tuned's (0.224), so its errors are no further off on the ordinal scale, but its class-level F1 is lower.

### D3 data and checks (Thu 3 Dec; `s26c_d3_data.py`, `s26d_d3_model.py`)
**How the data was pulled:**
- The 13 yearly batch exports ran one at a time, at about 40 minutes per year, so the whole pull would have taken about 8.5 hours.
- They were cancelled. The 2014 export had used 0.5 EECU-hours and was cancelled while running.
- The same images, `s17` composites aggregated to 90 m, were instead computed interactively with `computePixels`: one request per month and quarter of the grid, 8 in parallel, 364 requests in 28 minutes.
- The method is unchanged. Only the way the images are requested changed. Interactive requests report no EECU figure, but the batch probe implies about 13 EECU-hours for all 91 months.

**Data checks, inputs only:**
- 47% of the 90 m grid is vegetation, and 97.3% of vegetation pixel-months have valid NDVI and LST.
- On vegetation, NDVI ranges 0.12–0.70 and LST 14.6–48.7 °C (1st–99th percentiles).
- Exact zeros occur only off the vegetation mask, which D3 does not use.
- **Patch VHI against the D1 sample pixels** (fold 2018, 3,148 cell-months, inputs only): r = 0.975 between a patch's mean VHI and the mean `VHI_clip` of the cell's 30 m sample pixels. Both means are 48.6. The 90 m leave-one-year-out VHI therefore reproduces the point-based VHI.
- In the patches, 76.6% of pixels are vegetation, and about 72% of the pixels in held-out patches are valid.

**Before the run:**
- The self-test passed. The VHI formula was checked on known values, together with the rule that fewer than 5 reference years give NaN. A planted square of a class-specific VHI level at a random position was learned (macro F1 1.00).
  - The first planted pattern, a square in a class-specific quarter of the patch, was not learned (F1 0.10). That is expected: global average pooling discards position. The test was changed to a pattern the declared model can see. The model itself was not changed.
- A random-label smoke test ran end to end.
- **Device:** training runs on the M2's GPU (MPS): 0.26 ms per patch, against 0.72 on the CPU, timed on random tensors. Results on MPS are not bit-for-bit reproducible.
- The code was committed (`bbfbcd9`) before the run.

## Exploratory search E (declared Thu 3 Dec 22:45, before any E model ran; NOT part of the declared Phase 2 tests)
**Why:** on 3 Dec the user asked to find and train models overnight for a better score. This is a search, so it is reported **separately from D1–D3**, with the number of configurations tried, and it runs under the rules below. D3 runs to completion and is logged as declared, whatever E finds.

**Ceiling, computed first** (training years × training cells, labels only, no model):
- If every cell-month got its province-month modal class, macro F1 would be **0.586**. Per year it ranges 0.45–0.69, and 82.7% of cell-months are in their month's modal class.
- VHI tuned reaches 0.302. Most of the gap is therefore in recognising the province's state each month, not in ranking cells within a month. The search targets that.

**Inputs:**
- **Allowed:** satellite only. Cell-month and province-month means of `VHI_clip`, VCI, TCI, `NDVI_z` and `LST_TOA_z` from `features.csv.gz`. The province mean is taken over all valid pixels of the non-buffer cells. The previous two months are included; March comes from April's `_lag1`, for the `_z` values only.
- **Not allowed:** CHIRPS, ERA5, soil moisture or SPEI of any month or cell as an input, and `features_v1`.
- **Labels:** the current ones. **Rows:** the 33,642 training cell-months with ≥ 5 valid pixels, scored per cell-month, as for D2.

**The 14 configurations, fixed now.** Each turns a drought score (low = dry) into four classes with three cut-offs tuned for macro F1.
- **S1–S9, no model fitting, only cut-offs:**
  - S1: cell VHI.
  - S2: cell VHI, 3-month running mean.
  - S3: province VHI.
  - S4: province VHI, 2-month running mean.
  - S5: province VHI, 3-month running mean.
  - S6: 0.5 × cell + 0.5 × province, both 3-month VHI.
  - S7: province 3-month VHI as a z-score within its calendar month. The mean and SD come from the fit years. SPEI-3 is itself standardised per calendar month.
  - S8: the same z-score for cell 3-month VHI.
  - S9: 0.5 × S7 + 0.5 × S8.
  - Cut-offs come from a grid of 20 quantiles (5%–95%) of the fit years' scores.
- **M1–M5, regressions of SPEI-3; the predicted SPEI-3 is the score:**
  - M1: ridge, α = 1, at province level. The target is the province-month mean SPEI-3 of the training cells. The features are the 15 province means (5 variables × t, t−1, t−2) and month one-hot. The prediction applies to every cell.
  - M2: the same with α = 10.
  - M3: ridge, α = 10, at cell level, with the 15 cell features, the 15 province features and month one-hot.
  - M4: XGBoost regressor at cell level with the same features. Settings: 200 trees, depth 3, lr 0.05, subsample 0.7, colsample 0.7, min_child_weight 50, seed 0.
  - M5: the mean of M2's and M3's predictions.
  - Missing values are filled with the fit years' mean. For ridge, the features are standardised on the fit years.
  - Cut-offs are tuned on **out-of-fold** predictions: leave-one-year-out inside the fit years, never in-sample.

**Selection by nested leave-one-year-out CV:**
- For each outer year y, every configuration gets an inner score. That score is the mean, over the other 10 years j, of macro F1 on j, after fitting the configuration (model and cut-offs) on the remaining 9 years.
- The configuration with the best inner score is refitted on the 10 years and scored on y. A different configuration may be chosen in different outer folds.
- **The reported number is the nested procedure's mean outer macro F1,** compared fold by fold with VHI tuned (`A_v2_cv_folds.csv`). Each configuration's own outer score is also reported, but marked optimistic, because the best of 14 is chosen after the fact.

**Pass rule and test years:**
- The pass rule is the declared one: the nested mean must be ≥ 0.302 + 0.03, and better than VHI tuned in at least 2/3 of the folds.
- **If it passes:** the configuration chosen most often is fitted on all 11 training years and scored **once** on the temporal and strict test sets.
- **If it does not pass:** no test year is scored. Whether to look at the test years anyway is left to the user.

**Stop time:** 08:00 on Fri 4 Dec. Every configuration and fold is appended to `outputs/tables/E_search_*.csv`, failures included. Script: `src/s27_search.py`, run unattended.

### E round 1 result (run once, Thu 3 Dec; `s27_search.py`, `outputs/tables/E_search_*.csv`, `E_search_summary.txt`)
**Nested procedure:** mean macro F1 **0.372** (SD 0.136) and QWK 0.356, against VHI tuned's 0.302 and 0.224. It is better in **7 of 11 folds**.
- **The declared pass rule is not met.** The margin, +0.070, is above +0.03, but 7 folds is fewer than 2/3 of 11. **No test year was scored.**
- **Selected per outer fold:** M5 five times, M3 three times, and M2, M4 and S3 once each. The ridge regressions on province and cell means win almost every inner selection.
- **Each configuration's own outer score** (optimistic if the best is read after the fact):
  - M2 0.388, M5 0.385, M3 0.372, M1 0.357, M4 0.345;
  - every S configuration is ≤ 0.296. Cut-offs alone, on cell or province VHI running means, do not beat VHI tuned.

**Diagnostics, run after the result and labelled as such** (`E_round1_diagnostics.txt`):
- **Month one-hot.** Without it, the own outer scores are M2 0.351, M3 0.337 and M5 0.349, about 0.035 lower. More than half of the gain over VHI tuned (0.302) remains. So the gain is mostly satellite information at the province level, not a calendar prior. Calendar alone scores 0.246.
- **Wins that are not skill:** 6 of the 7 fold wins also beat VHI tuned's QWK. The exception is 2026, a wet year: macro F1 0.455 there, but QWK 0.004, and "always none" scores 0.50.
- **Uncertainty:** the paired difference to VHI tuned is +0.070, with SD 0.125 and SE 0.038 over 11 folds.
- **Reading:** a ridge regression of SPEI-3 on province-month satellite means (VHI, VCI, TCI, NDVI z, LST z, with two monthly lags), with cut-offs tuned out of fold, is the first method to score clearly above VHI tuned in this project. The evidence is suggestive, not established: 7 of 11 folds, about 1.8 SE, from a search. It fits the ceiling analysis: the gain comes from recognising each month's province-wide state.

### E round 2 (declared Thu 3 Dec 23:40, after round 1's results; still exploratory)
**This list was designed after seeing round 1's outer folds on the same 11 years.** Nesting does not remove that, so round 2's nested score is optimistic by an unknown amount.

**A round-2 pass does not unlock 2021–22.** Whether the test years are ever scored for an E model is the user's decision.

**Eight configurations, all without the month one-hot,** with the same nested procedure, cut-off tuning, inputs and rows as round 1:
- **R1:** province ridge, α = 10, lags 0–2 (M2 without month).
- **R2:** R1 plus the **previous season's** province means: the previous year's April–October mean of each of the 5 variables. This is a carry-over input, motivated by V3. For 2014 it is filled with the fit-year mean.
- **R3:** province ridge, α = 30, lags 0–2.
- **R4:** province ridge, α = 10, lags 0–2, VHI, VCI and TCI only.
- **R5:** province ridge, α = 10, lags 0–2, NDVI z and LST z only.
- **R6:** cell ridge, α = 10, with cell and province features (M3 without month).
- **R7:** the mean of R1 and R6.
- **R8:** the mean of R2 and R6.

Outputs: `outputs/tables/E2_search_*.csv`. Stop time 08:00 on Fri 4 Dec.

### E round 2 result (run once, Thu 3 Dec; `outputs/tables/E2_search_*.csv`, `E2_search_summary.txt`). The search stops here.
**Nested procedure:** mean macro F1 **0.392** (SD 0.147) and QWK **0.429**, against VHI tuned's 0.302 and 0.224. It is better in **8 of 11 folds**.
- **The rule's thresholds are met on paper, with three caveats:**
  - The list was designed after round 1, so the score is optimistic by an unknown amount.
  - One of the 8 wins is 2026, the wet year, with QWK 0.000. "Always none" scores 0.50 there, so that win is not skill. Without it, 7 of 10 years are wins.
  - 2015 is lost by 0.001.
- **As declared, no test year was scored.**
- **Selected per outer fold:** R8 five times, R7 three times, R5 twice and R2 once. R8 is the mean of the province ridge with previous-season inputs (R2) and the cell ridge (R6).
- **Own outer scores** (optimistic): R8 0.423, R5 0.382, R1 0.351, R7 0.349, R4 0.346, R2 0.346, R6 0.337 and R3 0.331. All 8 are above VHI tuned.

**What the two rounds show together (22 configurations in all):**
- The gain over VHI tuned comes from linear models of SPEI-3 on **province-month satellite means with lags**, plus a cell-level term, with cut-offs tuned out of fold.
- It does not come from the month indicator, from cut-offs on VHI alone, or from deep learning (D1–D3).
- The two nested estimates are 0.372 and 0.392, against 0.302. The round-1 estimate is the cleaner one: its list was fixed before any E result.
- **An honest summary:** about +0.07 macro F1 over VHI tuned in leave-one-year-out CV (round 1, SE about 0.04), from an exploratory search. It is not confirmed on held-out years.
- **Open for the user:** whether to spend the 2021–22 test years on one frozen E model, R8 or round 1's M5. They can be scored only once.

### D3 result (run once, Thu 3 Dec; `s26d_d3_model.py`, `outputs/tables/D3_cv_*.csv`, `D3_cv_log.txt`)
| Method | Mean macro F1 (SD) | QWK | Folds better than VHI tuned |
|---|---|---|---|
| VHI tuned (best reference) | 0.302 (0.048) | 0.224 | — |
| VHI Kogan | 0.285 (0.047) | 0.196 | 2 |
| **D3 patch CNN** | **0.282 (0.051)** | 0.219 | 2 |

- The references equal `A_v2_cv_folds.csv` in all 11 folds.
- **D3 does not pass**, so no test set is scored. It wins in 2018 (+0.01) and 2024 (+0.03).
- **What this means:** a CNN on one month's 90 m VHI patch, with references rebuilt per fold, ends up where the VHI threshold rules are, close to VHI Kogan. Spatial texture within a cell adds nothing that the cell's mean VHI does not already carry.
- **Deep learning overall:** none of D1–D3 passes the rule, and none reaches VHI tuned. The candidates that ran were reported by the Wed 9 Dec kill date, so none is reported as not run.

## Final model (declared Thu 3 Dec 23:37, commit ea2e764; brief: `docs/goal_final_model_prompt.md`)
The user asked for a finished product, built overnight without questions. This section fixes, **before any of it runs**: a last search round, the rule that picks the final model, and the single use of the test years.

### E round 3 (exploratory; designed after rounds 1–2, so its scores are optimistic by an unknown amount)
**The rules are those of rounds 1–2:** month-free, satellite inputs only, the same 33,642 rows, nested leave-one-year-out CV and cut-offs tuned out of fold. **New static input:** cell elevation (DEM), already used in C1. **Nine configurations:**
- **T1:** multinomial logistic regression (C = 0.1, standardised, class_weight balanced) on R2's province features: lags 0–2 and the previous season. The score is the expected class index, Σ p_k·k, where low means dry.
- **T2:** province ridge, α = 10, with lags 0–5 and the previous season. Lags before March are missing and filled with the fit-year mean.
- **T3:** province ridge on R2's features, with α chosen by leave-one-year-out inside the fit years from {1, 3, 10, 30, 100}.
- **T4, two-part:**
  - The province part is R2.
  - An anomaly ridge (α = 10) predicts the cell's SPEI-3 minus the province-month mean SPEI-3 of the fit rows.
  - Its inputs are the cell-minus-province anomalies of the 5 variables at lags 0–2, plus elevation.
  - The score is province plus anomaly. This targets within-month skill.
- **T5:** T4, with each anomaly input averaged over the cell's 3 × 3 neighbourhood in the same month (available cells only).
- **T6:** T4, with the anomaly ridge at α = 100.
- **T7:** T5, with T3's province part.
- **T8:** R8 recomputed as a control. It must reproduce round 2's own outer score, 0.423.
- **T9:** the mean of T4 and R6.

Outputs: `outputs/tables/E3_search_*.csv`.

### Selection rule for the final model
- **Candidates:** all 31 configurations from rounds 1–3 (S1–S9, M1–M5, R1–R8, T1–T9).
- **The final model** is the configuration with the best **own leave-one-year-out macro F1 over the 11 training years**. Ties within 0.001 go to the configuration listed first, which is the simpler one.
- **The honest CV estimate** of this whole selection is nested. For each outer year, pick the configuration with the best inner score among all 31, using the inner tables already written by each round, and take its outer score. That number is reported next to the final model's own LOYO score, which is optimistic.
- **Freezing:** the chosen configuration is fitted on all 11 training years, with cut-offs from leave-one-year-out out-of-fold predictions. It is saved as `outputs/models/final_model.joblib` and `final_model.json` (configuration, features, cut-offs, training years, code commit), and committed before any test-year label is read.

### Test years, used once
- **What is scored:** the frozen model, on the temporal test set (training cells × 2021–22) and the strict test set (test cells × 2021–22), with `s13`'s `score_table` (bootstrap 95% intervals over year-months). It sits beside VHI Kogan and VHI tuned from `baseline_scores.csv`.
- **Also reported:** a per-month table for 2021 and 2022, with the province-mean true and predicted SPEI-3 and the accuracy.
- **Reporting:** the result is reported as it comes. Nothing about the model changes after it.
- **The cell-month scoring unit** is the D2 one: the class is predicted per cell-month, on the same cell-months the VHI rules are scored on.

### E round 3 result (run once, Thu 3 Dec 23:41; `outputs/tables/E3_search_*`)
- **Checks:** the four references were recomputed on the pixel rows and equal `A_v2_cv_folds.csv` in all 11 folds. The control T8 reproduces round 2's R8 in every fold (own outer mean 0.4225).
- **Nested selection over T1–T9:** mean macro F1 0.426 (SD 0.155), QWK 0.418, better than VHI tuned (0.302) in 9/11 folds. Six of the 11 outer folds picked the control T8 or the blend T9 that contains R6. Round 3 was designed after rounds 1–2, so this number is optimistic by an unknown amount.
- **Own outer scores:** T8 0.423, T9 0.409, T4/T6 0.352, T5 0.350, T1 0.319, T2 0.305, T3 0.285, T7 0.275.
- **What did not help:**
  - the cell-anomaly two-part models (T4–T6) and their smoothing;
  - the logistic regression (T1);
  - province lags 3–5 (T2);
  - α chosen by inner CV (T3, T7).
  None of them beats R8. The cell term helps as a plain cell ridge (R6, in R8), not as an anomaly model.
- **Viewed while writing the test code** (before any model score on the test years): `baseline_scores.csv`, the Phase 1 VHI test scores, which were published in Phase 1. No 2021–22 label was read, and the selection is mechanical, so this cannot change it.

### Final model: selection and freeze (Thu 3 Dec 23:47; commits 441d655, 3a13081)
- **Selection** (`s28_final_model.py select`):
  - The declared rule picks **R8**, the province ridge R2 plus the cell ridge R6, each with weight 0.5. Its own leave-one-year-out macro F1 is 0.4225 (QWK 0.428).
  - T8 has the identical score; R8 is listed first, so the tie goes to it.
  - This own score is optimistic, because R8 is the best of 31 configurations.
- **Honest estimate:** nested selection over all 31 configurations gives macro F1 **0.392** (SD 0.134) and QWK 0.414, against VHI tuned at 0.302 and QWK 0.224. It is better in 8/11 folds. The paired difference is +0.091 (SE 0.034).
- **Freeze** (`s28_final_model.py freeze`):
  - **Fit:** the model is fitted on all 33,642 training cell-months (11 years). The cut-offs come from leave-one-year-out out-of-fold scores: SPEI-3 −1.060, −0.871, −0.547.
  - **Inputs:** the 35 features are satellite only. An asserted check finds none of the forbidden inputs.
  - **Check:** the explicit frozen parts reproduce `s27.model_pred("R8")` to 1e-9.
  - **Saved:** `outputs/models/final_model.joblib` and `.json`. The test-row predictions are written without labels to `outputs/tables/final_test_predictions.csv`. All of this is committed before the test scoring.

### Final model: test years, scored once (Thu 3 Dec 23:48; `outputs/tables/final_test*`)
This is reported as it came, and the model was not changed afterwards.

| Set | Method | Macro F1 [95% CI] | QWK [95% CI] | Accuracy |
|---|---|---|---|---|
| Temporal test (6,216 cell-months) | **final model R8** | **0.207** [0.055, 0.325] | **0.100** [−0.395, 0.508] | 0.242 |
| | VHI Kogan | 0.242 [0.155, 0.299] | 0.023 | 0.310 |
| | VHI tuned | 0.215 [0.135, 0.268] | 0.001 | 0.247 |
| Strict test (1,261) | **final model R8** | **0.197** [0.043, 0.322] | **0.112** [−0.377, 0.514] | 0.236 |
| | VHI Kogan | 0.274 [0.175, 0.352] | 0.132 | 0.339 |
| | VHI tuned | 0.223 [0.124, 0.313] | 0.103 | 0.242 |

**Reading:**
- **The CV gain does not carry over to 2021–22.** On macro F1 the final model is below both VHI rules on both test sets, though the intervals overlap widely. QWK is a little higher than VHI tuned on the temporal set.
- **There are only 14 year-months,** and the classes are mostly province-wide, so this test has very little resolving power. But it is the only untouched evidence, and it does not confirm the CV estimate. The CV estimate of 0.392 came from a search over 31 configurations.
- **Per month** (`final_test_months.csv`):
  - **2021:** the model is right in June–July, when severe drought had set in, at accuracy 0.99 and 0.58. It misses April–May (predicted "none" while SPEI-3 was −1.6 to −1.8), so the vegetation responds late. In August–October it stays dry after the rain returned.
  - **2022, the carry-over case:** the model predicts dry classes in June–August while SPEI-3 was wet (+0.6 to +1.1); accuracy is 0.00–0.14. The vegetation still showed 2021's drought. This is the carry-over effect V3 described. The satellite inputs cannot separate it from a new meteorological drought.
- **Consequence for the product:** the final model is delivered as the project's best CV model, with the test result stated beside it everywhere. VHI (Kogan) stays the reference classification on the web map. The model layer is labelled as experimental.

**Deviation (freeze runs):** the freeze ran three times on Thu 3 Dec, 23:46–23:47.
1. The first run wrote the joblib and the test-row predictions, then crashed while writing the JSON (numpy integers).
2. The second ran after the fix, but before `s28_final_model.py` was committed, so it recorded the wrong code commit.
3. The third run, after the commit, is the frozen model.

All three fitted the same data with the same deterministic code: same cut-offs, same class counts. No test label was read in any of them. Since the test was scored, `freeze` refuses to run.

### Final model: product (declared before it ran)
**`s28_final_model.py product`** loads the frozen model and never refits it.
- **Rows:** every cell-month from April to October 2014–2026 that has at least 1 valid VHI pixel. Buffer cells and test cells are included.
- **Cell inputs:** cell means are computed as in `s27`, and asserted equal on the non-buffer cells. Province inputs are `s27`'s, from the non-buffer cells, as in training.
- **Flags:** fewer than 5 pixels (outside the scoring unit), buffer cell, and inputs filled with the training mean.
- **Checks:**
  - the product scores equal the frozen model on all 48,035 search rows;
  - the product equals `final_test_predictions.csv` on the 14,393 test rows.
- **Season class:** the modal monthly model class (`s13` vote, ties to the drier class), where at least 4 months are predicted. A season mean of the score is not used, because the cut-offs were tuned on monthly scores.
- **Outputs:**
  - `outputs/maps/model_YYYY_MM_class.tif` and `model_season_YYYY_class.tif` (COG, embedded colours, `.qml`; same grid as `spei3_*_class.tif`);
  - `outputs/tables/final_model_predictions.csv.gz`.
- **Model score:** the predicted SPEI-3, shrunk towards the mean by ridge and averaging. It is published as a model score in the CSV only, not drawn on the SPEI-3 axis.

### Final model: web layer, engineering, documents (Thu 3 Dec 23:50 – Fri 4 Dec 00:05; commits 4f0ced7–f999b29)
- **Web map:**
  - **New layer:** "Model tahmini (deneysel)", by season and by month. Its legend uses the SPEI-3 class ranges, and a note gives the CV and test scores and the limits.
  - **Cell chart:** two class strips per month, SPEI-3 and the model.
  - **Checked in the browser pane:**
    - July 2021 shows mostly severe;
    - July 2022 and the 2022 season show mild/none, matching `final_model_season_shares.csv`;
    - a cell click shows the strips, and the model's strip equals the CSV for 2022.
  - **Console:** the only error is an `AbortError` from an image load that was interrupted by fast slider moves on an earlier page load. It is harmless.
- **Engineering:**
  - `tests/`: 16 pytest tests, covering:
    - `fast_f1` against `s13`, and the cut-off tuning;
    - the VHI formula, its 5-year rule and the left-out year;
    - that the GRU has no future leak;
    - the final model: reload, cut-offs, test and product predictions, satellite-only inputs, and the rebuilt inputs, which need data.
  - `requirements.txt` pins the direct dependencies; `requirements-lock.txt` is the full freeze; there is a `Makefile` and a `pytest.ini`.
  - **Fresh clone:** `git clone`, `uv venv --python 3.12`, `uv pip install -r requirements.txt`, then pytest. Result: 15 passed, and 1 data test skipped (data is not in git).
- **Documents:** `docs/model_card.md`, `docs/rapor/07_nihai_model.md`, the README (final-model row and section, products, setup) and the plan.
- **Exploratory status:** "PASSED" in `E3_search_summary.txt` / `E3_decision.json` applies the CV pass rule to an exploratory round. It was never a confirmation, and the single test did not confirm it.
- **Reference checks in rounds 1–2:** only round 3 recomputed the four references; rounds 1–2 asserted the row count and read VHI tuned from `A_v2_cv_folds.csv`. Round 3's check, on the same rows and folds, together with the control T8 = R8 identical in every fold, covers them.
- **Correction (00:10):** the first model card and report chapter 7 said the model uses native-temperature labels. That was wrong: it uses the original `labels_cell_month.csv`, and the native labels were a sensitivity check only. Both documents are corrected.
- **Makefile:** it has no targets for the declared single runs (`s26 run`, `s26d run`, `s27 run/run2/run3`, `s28 freeze/test`). Re-running them would overwrite the committed result tables; `s27`'s stop time would also cut the search short after 08:00 on 4 Dec. Nor does it run the Earth Engine steps, which use quota.

## Phase 3: every route to better scores (declared Fri 4 Dec, before any Phase 3 model, data pull or score)
**Why.** The frozen R8 was not confirmed on 2021–22 (0.207 against VHI tuned 0.215). The diagnosis from Phases 1–2:
- the label: ceiling 0.586, within-month VHI–SPEI-3 r 0.01;
- the sample: about 76 independent training year-months;
- the 3-month label misses carry-over (V3, 2022) and the late spring response;
- irrigated and tree pixels are decoupled from drought.

The user asked (4 Dec) for every route to be tried, using parallel subagents, with the coordinator advising. The user also said: continue without asking.

**Rules for all of Phase 3**
- **Run gate:** each agent writes its script and a self-test on synthetic or shuffled labels, then stops. The coordinator reviews and commits the code, and only then is the real run started, once.
- Every track below is declared here before its code runs, and each declared run happens once. Scoring scripts refuse to rerun once their result file exists, as `s28` does.
- Nested leave-one-year-out CV is used wherever a configuration is selected. Cut-offs are tuned on out-of-fold predictions only (`s27.fit_apply`).
- **Pass rule:** nested mean macro F1 ≥ the best reference's mean + 0.03, and better than that reference in at least 2/3 of the folds.
- **Separate references.** Each track has its own references on its own rows and folds. Phase 3 numbers from another task, sensor or row set are never compared with 0.392, 0.302 or `A_v2`.
- **Spent folds.** 2021–22 are spent, and the 11 Landsat folds have been searched 31+ times. Tracks C, D and H on those folds are exploratory, whatever their score.
- **Frozen files.** The frozen R8, `s27`, `s28` and `config.py` are not changed. New scripts import `s27` with `sys.argv=[argv0, "lib"]`.
- **Fresh test.** Track A is the only route with a fresh, untouched test.
- **Process.** Commits stay local and nothing is pushed without the user's OK. Subagents write scripts and outputs; only the coordinator edits this spec and commits.

**Dropped, with reasons:**
- long lags on Landsat, because round 3's T2 covered them;
- SPEI-6 classes, already worse in CV (Tue 24 Nov);
- soil-moisture classes as a target, because their cut-offs would be arbitrary;
- new deep-learning architectures, because D1–D3 failed;
- 30 m within-month spatial models, because within-month r is 0.01.

### Track A: a long record with MODIS, 2000–2026 (fresh test years)
**A1 labels (`s29_labels_long.py`, already run, labels only, no satellite data; `data/climate/labels_long_cell_month.csv`).**
- SPEI-3 for April–October 2000–2026 comes from `spei3.nc`, whose 1991–2020 reference is fixed. 112,236 rows; the 2014+ rows equal `labels_cell_month.csv`, and the class counts equal `class_counts_by_year.csv`.
- **Test-year rule, mirroring `s05`:**
  - eligible years are 2001–2013 (2000 has no satellite lags);
  - the dry year is the lowest growing-season mean SPEI-3;
  - the near-normal year has the smallest |mean| among the rest, such that the pair contains all four classes.
- **Result:** **2010** (−0.83) and **2004** (−0.13), with none 3,853, mild 1,408, moderate 1,509 and severe 328 (`test_years_long.json`).
- **Training years:** the other 24 years of 2001–2026, including the spent 2021–22. 2000 only supplies lags and the previous season.
- **Provenance:** the design review (a planning subagent, 4 Dec) had already named the expected pair (2010 + 2004) from a quick look at the label table before this rule was adopted. The rule is the `s05` mirror proposed at the same time; the alternative "dry year + following year" (2010 + 2011) was not taken. Only labels were seen; no satellite data for 2000–2013 existed.
- **Classes per test set** (non-buffer cells):

  | Set | Year | None | Mild | Moderate | Severe |
  |---|---|---|---|---|---|
  | Temporal | 2004 | 2,688 | 326 | 171 | 0 |
  | Temporal | 2010 | 825 | 930 | 1,184 | 246 |
  | Strict | 2004 | 531 | 82 | 31 | 0 |
  | Strict | 2010 | 137 | 187 | 229 | 91 |

  Both sets contain all four classes, but all severe cell-months come from 2010, and the strict set has only 91 of them.
- **No-skill folds, labels only (computed before any MODIS data):**
  - In the 24 training folds, "calendar" equals "always none" in every fold, with mean macro F1 0.267: the majority class is "none" in every calendar month.
  - Four folds are at least 90% "none": **2002 (100%), 2005 (98.9%), 2011 (91.4%) and 2026 (100%)**. There, "always none" scores 0.50–1.00 and any drought call is penalised.
  - **Declared:** the mean is taken over all 24 folds. The 2/3 win condition is applied over the other **20** folds, because a win or loss in a near-all-none fold says nothing about drought skill. The 24-fold win count is reported beside it.
- **The sample, honestly:** the year count goes from 11 to 24, but the drought content grows less. Of the 13 added years, only 2006 and 2008 have severe cell-months; most are wet or near-normal.
- **Rows:** the `s05` cell split stays. Fitting uses train cells × training years. The test sets are temporal (train cells × 2004/2010) and strict (test cells × 2004/2010). Buffer cells are never scored.

**A2 pull (`s30_modis_pull.py`).**
- **NDVI:** MOD13Q1.061 NDVI, with SummaryQA ≤ 1.
- **LST:** MOD11A2.061 `LST_Day_1km`, with QC bits 0–1 ∈ {0, 1} and LST error (bits 6–7) ≤ 2 K. Terra only.
- **Monthly value:** the mean of the valid composites whose start date falls in the month, from Jan 2000 to Sep 2026.
- **Grid:** `computePixels` on a 0.0025° grid that subdivides the 0.05° climate grid exactly (the `s23` pattern), stored as int16. LST is resampled to this grid by nearest neighbour.
- **WorldCover:** class fractions are pulled once on the same grid.
- **Cost check:** `s30 test` times one month first. Abort if the projection is above 20 EECU-h.
- **Overpass drift:** the monthly mean `Day_view_time` is logged.

**A3 features (`s31_modis_features.py`).**
- **Pixel z-scores and VHI:**
  - per sub-pixel and calendar month, NDVI and LST mean, SD, min and max come from the training years, leaving out the row's own year;
  - for 2004 and 2010, the statistics come from all training years;
  - at least 10 years are required.
  - From these: `NDVI_z`, `LST_z`, VCI, TCI, `VHI` = 0.5 VCI + 0.5 TCI, and `VHI_clip` clipped to 0–100.
- **Disclosure:** the outer fold year's unlabelled satellite values enter the other years' statistics, as in the existing pipeline.
- **Three masks** (sub-pixel shares from WorldCover):
  - `all`: tree, shrub, grass and crop ≥ 2/3;
  - `cg`: crop and grass ≥ 2/3;
  - `rf`: `cg` minus a MODIS summer-green proxy, using the `s11` rule (Otsu threshold on mean July–August NDVI) from training years only, and below 1,500 m.
- **Rows and model inputs:**
  - a scored cell-month needs at least 20 valid `all` sub-pixels;
  - cell-month and province-month means, the province taken over non-buffer cells;
  - lags t−1 and t−2 use the real previous months, and previous-season means are April–October of year − 1;
  - the column names follow `s27` (`c_*`, `p_*`, `pp_*`).
- **Bridge check, 2014–2026 (no gate, descriptive, label-free):** r of MODIS against Landsat cell-month `VHI_clip` on train cells, per month and pooled. No label is joined at this stage.
- **Column names:** MODIS LST z is written as `LST_TOA_z`, so `s27`'s column lists apply unchanged; the name is kept for code reuse only (it is MODIS LST, not Landsat TOA).

**A4 search (`s35_modis_search.py`).** Nested leave-one-year-out over the 24 training years. Configurations (MODIS analogues of `s27`'s, same columns and alpha):
- **MA1:** R2, the province ridge with lags 0–2 and the previous season, α 10.
- **MA2:** R6, the cell ridge with cell and province lags 0–2, α 10.
- **MA3:** R8, the mean of MA1 and MA2.
- **MA4:** T2, the province ridge with lags 0–5 and the previous season, α 10.
- **MA5:** MA3 with means from the `cg` mask.
- **MA6:** MA3 with means from the `rf` mask.

**References** on the same rows and folds:
- always none and calendar, as in `s15`;
- MODIS VHI Kogan (20/30/40) and MODIS VHI tuned (one cut-off set from 10–60 in steps of 5, tuned on the fit years), both by sub-pixel majority vote as in `s13.majority`, from cells with at least 20 sub-pixels.

**Pass rule:** as above, against the best of these, with the win condition over the 20 folds that are not near-all-none (see A1).

**If it passes:**
- the selected configuration is frozen on all 24 training years, with cut-offs from inner out-of-fold predictions;
- then 2004 and 2010 are scored **once**, temporal and strict, against MODIS VHI Kogan and MODIS VHI tuned (tuned on all training years);
- the script refuses to rerun.

**If it does not pass:** 2004 and 2010 stay unscored.

**Stated in advance:** two test years have little power, so the headline result is the 24-fold nested CV, and the test is the confirmation.

**Amendment window:** configuration fixes are allowed until the end of Sun 6 Dec, before any label is joined to MODIS features, for data defects found in the pull or bridge check. Each is logged here.
**After the search (descriptive, labelled):** MODIS VHI tuned in leave-one-year-out on the 11 Landsat training years, beside `A_v2`'s 0.302. This joins labels, so it runs only after the configuration list is frozen and the search has run.

### Track C: what is scored (`s32_rescore.py`; 11 Landsat folds, the 33,642 `s27` training rows; exploratory)
**Out-of-fold predictions:** R8's are regenerated with `s27.fit_apply` (fixed configuration, leave-one-year-out, no selection). The references are recomputed as in `s27.check_references` and asserted equal to `A_v2_cv_folds.csv` on the 4-class task first.

**C1, primary: binary drought, SPEI-3 < −1 (moderate or severe) against not.**
- **Metric:** 2-class macro F1.
- **R8:** one cut-off on its predicted SPEI-3, tuned on inner out-of-fold predictions.
- **References** (pass rule against the best):
  - always "no drought";
  - calendar (the majority binary class per calendar month in the fit years);
  - VHI Kogan (pixel class moderate or severe, i.e. VHI < 30, by pixel majority vote);
  - VHI tuned (one VHI cut-off from 10–60 in steps of 5, tuned on the fit years, pixel vote).
- **Caveat:** R8 was chosen on 4-class macro F1 in these same folds, so C1 is optimistic.

**C2, descriptive:**
- binary drought at SPEI-3 < −0.5;
- 4-class QWK;
- seasonal province classes: the class of the province-season mean SPEI-3, against the class of the mean of R8's out-of-fold predictions, with cut-offs re-tuned leave-one-year-out (n = 11, no pass rule).

**C code review, before the run (Fri 4 Dec):**
- **Seasonal tuning amendment:** with only 10 seasonal points, the `s27.tune` quantile grid starts above the minimum, so the lowest year would always be called severe. The seasonal cut-offs therefore come from an exhaustive search over −inf, +inf and the midpoints between sorted scores, which lets a class stay empty. This was found by the agent's dry run on shuffled labels; no real C score had been seen.
- **Interpretations fixed with the code:**
  - binary Kogan is VHI < 30 for C1 and VHI < 40 for C2;
  - a vote tie goes to drought;
  - the pass rule needs 8 of 11 strict wins;
  - C3 is scored as 4-class macro F1.
- **Selftest:** all six checks pass, including the references equal to `A_v2` in all 11 folds.
- **Shuffled-label dry run:** R8 beat the best reference by only +0.010 to +0.019. That is the noise level the +0.03 margin has to clear.

**C3, a different task:**
- **Target:** SPEI-12 classes with the same cuts. SPEI-12 is computed from `spei3.nc`'s D with `glo_spei` (`s16` recipe, 1991–2020 reference).
- **R8 refit** on the SPEI-12 target.
- **References:** always none, calendar, VHI Kogan, and VHI tuned (tuned to SPEI-12).
- **Pass rule** reported, labelled "different target, not comparable to SPEI-3".

### Track D: rainfed masking (`s33_rainfed.py`; 11 Landsat folds; exploratory)
**Amendment:** `s11` said the irrigation proxy is "for reporting only, never as a feature". Here it is used as a **pixel mask** for feature construction, not as a feature.
- **Masked means:** cell-month and province-month means are recomputed from the rainfed/pasture stratum only: WorldCover crop or grass, and not `irrigated_proxy`.
- **Rows:** the same as `s27`, so the references stay identical. A cell with no rainfed pixels gets the fit mean.
- **Configurations:**
  - **DR1:** R8 on rainfed means, both cell and province.
  - **DR2:** R8 with rainfed province means and all-pixel cell means.
- **Selection:** nested over {R8, DR1, DR2}. Each configuration's own leave-one-year-out score is also reported.
- **Pass rule:** against VHI tuned. Reference check asserted.

**D code review, before the run (Fri 4 Dec):**
- **Selftest:** 13 of 13 checks pass. With every pixel included, the rebuilt columns equal `s27`'s. The mask equals the `s11` rainfed/pasture stratum (11,146 of 13,529 non-buffer pixels). R8 reproduces E2 in every fold (0.4225).
- **Disclosure:** `irrigated_proxy` uses each pixel's July–August NDVI over the training years, including the outer fold's year. This is unlabelled satellite data, the same disclosure as for VCI/TCI.
- **Interpretation:** a tie in the inner selection goes to R8.

### Track H: antecedent climate, a hybrid that is NOT satellite-only (`s34_hybrid.py`; 11 Landsat folds; exploratory, never the main model)
**Antecedent inputs end at t−3 or earlier**, so they share no month with the SPEI-3 window t−2..t:
- SPEI-12 at t−3 (covering t−14..t−3);
- root-zone soil moisture z at t−3, t−4 and t−5 (`soil_moisture_monthly.nc` `sm_root`, z per cell and calendar month against 1991–2020);
- cell and province means of each.

**Configurations:**
- **H1:** R8 plus the antecedent inputs.
- **H2:** antecedent inputs only (cell + province ridge, α 10, built like R8), showing how much is climate persistence.

**References:**
- the four `A_v2` references;
- **H0, climate persistence:** SPEI-3 at t−3 with three cut-offs tuned on the fit years.

**Pass rule** against the best of these five. Labelled "hybrid: uses climate inputs that share the data source of the label (CHIRPS, ERA5-Land)".

**H code review, before the run (Fri 4 Dec):**
- **Selftest:** 17 of 17 checks pass. Every antecedent column uses only months at t−3 or earlier, and garbling climate from a given month leaves all earlier rows unchanged. H1 with no antecedent inputs equals R8. H0 recovers synthetic cut-offs.
- **Disclosures:**
  - the fit rows of year y+1 carry SPEI-12 windows that cover the held-out year's climate. These are inputs, not labels.
  - Both 1991–2020 reference periods include 2014–2020.
- **Interpretations:**
  - the province antecedent mean is unweighted over the 547 non-buffer cells;
  - the cell ridges also take the province antecedents, mirroring R6;
  - the best-of-five reference is the one with the highest mean, and wins are counted against it.

### Track C result (run once, Fri 4 Dec 00:56; `s32_rescore.py`, `outputs/tables/C_*`)
**Checks:** the 4-class references equal `A_v2` (difference 0.0), and R8's out-of-fold classes equal `E2_search_outer` in all 11 folds.

| Task | R8 | Best reference | Difference | R8 wins | Pass rule |
|---|---|---|---|---|---|
| **C1 (primary): binary, SPEI-3 < −1, 2-class macro F1** | **0.697** | VHI tuned 0.579 | **+0.118** | **6/11** | **not met** (needs 8/11) |
| C2: binary, SPEI-3 < −0.5 | 0.626 | VHI Kogan 0.583 | +0.043 | 7/11 | descriptive |
| C2: 4-class QWK | 0.428 | VHI tuned 0.224 | +0.204 | | descriptive |
| C3: SPEI-12 4-class (a different task) | 0.359 | always none 0.381 | −0.023 | 6/11 | not met |

- **C1:** the mean gain is large, but R8 loses 5 folds to VHI tuned: 2014, 2018, 2019, 2023 and 2025.
  - In 2015, 2020 and 2026 R8 scores 0.98–1.00, because it gets "no drought" or "all drought" months right at the province level.
  - The mean is carried by a few province-wide calls. That is the same pattern as the 4-class result.
  - R8 has the best drought-class F1 (0.537 against 0.426) and the best balanced accuracy (0.710 against 0.651).
- **C2, seasonal (n = 11):**
  - R8: macro F1 0.452, QWK 0.703, accuracy 0.636.
  - VHI season mean with the same tuning: macro F1 0.479, QWK 0.593, accuracy 0.636.
  - Correlation with the season-mean SPEI-3: R8 0.831, VHI 0.858.
  - At the season scale R8 adds nothing clear over VHI.
- **C3:** with SPEI-12 as the target, nothing beats "always none". Satellite data does not track the 12-month index month by month.
- **Reading:**
  - Recasting the task as "drought or not" makes R8's numbers look larger, but does not make its advantage more consistent across years.
  - No route in Track C meets the declared rule.
  - These folds are spent, so nothing here would be a confirmation in any case.

### Track D result (run once, Fri 4 Dec 00:59; `s33_rainfed.py`, `outputs/tables/D_rainfed_*`)
**Checks:** the reference check is equal, and the R8 control equals E2 in every fold.

| | Macro F1 | QWK |
|---|---|---|
| Nested over {R8, DR1, DR2} | 0.421 | 0.411 |
| VHI tuned | 0.302 | |
| R8, own leave-one-year-out | **0.423** | 0.428 |
| DR1 (rainfed cell + province), own | 0.404 | 0.407 |
| DR2 (rainfed province only), own | 0.416 | 0.407 |

- **Wins:** the nested procedure beats VHI tuned in 8 of 11 folds, so the declared rule is formally "PASSED".
- **Reading: rainfed masking does not help.**
  - Both rainfed variants score below plain R8 on their own.
  - The inner selection picked R8 in only 4 of 11 folds. The "pass" is R8's own CV margin over VHI tuned, which is already known and was not confirmed on 2021–22.
  - Restricting to rainfed pixels removes about 18% of the pixels without giving a cleaner drought signal at the province-month level that the model uses.

### Track H result (run once, Fri 4 Dec 01:00; `s34_hybrid.py`, `outputs/tables/H_hybrid_*`; HYBRID, not satellite-only)
**Checks:** the reference check is equal, and the date check asserts that every antecedent input is at t−3 or earlier.

| | Macro F1 | QWK |
|---|---|---|
| Nested over {H1, H2} (H1 in every fold) | 0.367 | 0.390 |
| Best reference, VHI tuned | 0.302 | |
| H1 (R8 + antecedent climate), own | 0.367 | 0.390 |
| H2 (antecedent climate only), own | 0.123 | −0.084 |
| H0 (climate persistence, SPEI-3 at t−3) | 0.229 | |

- **Wins:** the nested procedure beats VHI tuned in 8 of 11 folds, so the declared rule is formally "PASSED".
- **Reading: carry-over inputs make R8 worse.**
  - H1, at 0.367, is below plain R8 (0.423).
  - Antecedent climate alone, at 0.123, is below "always none". Climate persistence at t−3, at 0.229, is below VHI.
  - The 2022-style carry-over seen in V3 does not show up as a usable monthly predictor of SPEI-3. The 3-month label has no memory, so antecedent dryness adds noise to its prediction.
  - The pass against VHI comes from R8's satellite part.

### Track A data result and amendment (Fri 4 Dec, inside the amendment window; no label joined to any MODIS feature)
**Pull and features** (`s30`, `s31`; commit f5417ac; `outputs/tables/M_*`):
- **Cost:** 0.55 EECU-h, measured with Earth Engine's profiler. The grid check shows the SRTM 20×20 block mean equals `cells.csv` elevation exactly.
- **Sub-pixels:** all 182,882, cg 171,371, rf 145,579. 6.8% of non-buffer rows have fewer than 20 sub-pixels: 37 cells never reach 20.
- **Bridge, 2014–2026, train cells**, pooled cell r | province-month r:

  | Variable | Cell r | Province-month r |
  |---|---|---|
  | VHI_clip | 0.68 | 0.75 |
  | VCI | 0.79 | 0.90 |
  | NDVI_z | 0.81 | 0.92 |
  | TCI | 0.37 | 0.46 |
  | LST z | 0.41 | 0.49 |

  September is lower (VHI r 0.46), unexplained.

**Logged choices** (agent, accepted):
- the statistics years include 2000;
- lags are built over all 12 months;
- sub-pixel centres lie inside Malatya;
- NDVI and LST are resampled nearest-neighbour;
- sub-pixel VHI is stored as a uint8 floor.

**Defect: overpass drift.**
- **Terra:** the Apr–Oct mean `Day_view_time` holds at 10.94–10.99 h in 2002–2020. It then moves 14, 26, 45, 72 and 104 minutes earlier in 2022–2026.
- **Aqua** (check `s30b_aqua_viewtime.py`, 0.016 EECU-h): 13.09–13.20 h until 2020, then 6, 16, 36, 71 and 112 minutes later. **Aqua is not a drift-free alternative.**
- **LST:** MODIS minus Landsat province-year LST z (common 2014–2026 baseline) goes from +0.37 (2014–20) to −0.47 (2021–26), with −1.53 and −1.64 in 2025–26.
- **Statistics:** because the drifted years enter the LST statistics, TCI is biased in every year, 2004 and 2010 included. Mean TCI in 2000–2013 is 26–40.

**Check 1 (label-free; `outputs/tables/M_check1_ndvi_drift.*`): is the NDVI rise the same drift? No.**
- MODIS against Landsat province-year NDVI z on the same baseline: r = 0.967. The mean gap is −0.03 (2014–20) against +0.05 (2021–26).
- The high NDVI in 2023–26 is therefore real.
- Over the statistics years, MODIS province NDVI z has a linear trend of +0.95 SD per decade (r with year 0.82): negative throughout 2000–2009 (−0.65 to −1.30), positive in most years since 2015.

**Amendment, chosen by the rule written before Check 1** ("no NDVI gap → NDVI-only inputs on all years, detrended"):
1. **Inputs.** Track A uses **no LST, TCI or VHI**. No fitted LST correction is attempted, because it would add free parameters and need climate data.
2. **Detrending.** Before any z-score or VCI, NDVI is detrended per sub-pixel and calendar month:
   - a linear trend in year is fitted by OLS on the statistics years, leaving out the row's own year for training-year rows;
   - for 2004 and 2010, all statistics years are used;
   - the trend is subtracted and the mean level is kept;
   - at least 10 years are required.
   
   Then `NDVI_z` (detrended) and `VCI` (detrended, with min and max from the same statistics years and leave-own-year-out) are computed.
3. **Configurations** MA1–MA6 are unchanged in form, with `VARS = [VCI, NDVI_z]` in place of the five variables.
4. **References** use the same corrected inputs and are computable on every scored row. They are labelled **VCI**, not VHI:
   - always none and calendar;
   - **VCI fixed (20/30/40)**, the Kogan cut-offs applied to VCI by sub-pixel majority vote;
   - **VCI tuned** (one cut-off set from 10–60 in steps of 5, tuned on the fit years, sub-pixel vote).
   
   The pass rule is against the best of these.
5. **Years and folds are unchanged:** 24 training years and 20 folds for the win condition. The test years stay 2004 and 2010, and the test-year rule is not rerun.
6. **Bridge check** for the new inputs: MODIS against Landsat cell-month and province-month VCI and `NDVI_z` (2014–2026, label-free). Logged; no gate.
7. **Previous-season inputs (`pp_*`)** of VCI and `NDVI_z` for 2001 use 2000. MOD13Q1 starts on 18 Feb 2000, so April–October 2000 is complete.

### Track A code review, before the search runs (Fri 4 Dec)
**`s31b_modis_ndvi.py`** (label-free, run; `outputs/tables/M2_*`):
- **Selftest:** 6 of 6 checks pass, including the leave-one-year-out trend equal to a brute-force polyfit, and the test years never entering a trend or statistic.
- **Detrending:** the province `NDVI_z` trend goes from +0.69 per decade (r 0.77) to +0.03 (r 0.05).
- **Bridge (`all` mask), MODIS detrended against Landsat:**

  | Variable | Cell r | Province-month r |
  |---|---|---|
  | VCI | 0.768 | 0.857 |
  | NDVI_z | 0.787 | 0.863 |

  These are a little lower than before detrending (0.79 / 0.90 and 0.81 / 0.92), partly because Landsat is not detrended.

**`s35_modis_search.py`** (selftest only before this commit):
- **Selftest:** 21 of 21 checks pass. They include:
  - R2/R6/R8/T2 equal `s27` exactly on `s27`'s frame;
  - the outer year never enters a fit;
  - no 2004/2010 row is in the frame (70,200 rows);
  - the pass-rule boundary at 14/20 wins;
  - the rerun guards;
  - freeze writing the test predictions without labels.
- **Shuffled-label nulls:**
  - row shuffle: nested 0.244 against the best reference 0.226;
  - year-block shuffle: nested 0.121 against 0.218. Under a year-structured null, province-wide calls score below "always none".
- **Freeze rule fixed here:** if the pass rule is met, the configuration with the best **own 24-fold leave-one-year-out** macro F1 is frozen, ties going to the first listed. This is the same rule as the final model's selection.
- **Interpretations:**
  - the fitting rows are the scored rows (`n_all` ≥ 20);
  - MA5/MA6 keep the `all` rows and fill missing cg/rf inputs with the fit mean;
  - votes use `s13.vote`.

### Track A result (run once, Fri 4 Dec 02:23; `s35_modis_search.py`, `outputs/tables/MA_search_*`, `outputs/models/MA_decision.json`)
**Nested leave-one-year-out over MA1–MA6 on 24 years** (70,623 cell-months; no 2004/2010 row in the frame, asserted):

| | Macro F1 | QWK |
|---|---|---|
| **Nested procedure** | **0.282** (SD 0.150) | 0.111 |
| Always none / calendar | 0.269 | 0 |
| VCI fixed | 0.227 | |
| VCI tuned | 0.238 | |

- **Pass rule:** the best reference is always none, and the difference is +0.012. Wins: 14 of the 20 win folds (15 of 24 in all). **The rule is not met.** As declared, **2004 and 2010 stay unscored**, and nothing was frozen.
- **Own leave-one-year-out:** MA1 0.257, MA2 0.294, MA3 0.291, MA4 0.274, MA5 0.281, MA6 0.294. MA6 (rainfed means) was selected most often (10 of 24 folds); the differences are small.

**Bridge CV (descriptive; `MA_bridge_cv.txt`):** on the 11 Landsat training years and the same cell-months, MODIS detrended VCI tuned scores 0.239, against Landsat VHI tuned's 0.302 and VHI Kogan's 0.285.

**Reading:**
- **Losing the thermal channel costs more than the extra years gain.** On the same years and cells, vegetation-only MODIS references lose about 0.06 against Landsat VHI, and an NDVI-only model reaches only "always none" + 0.01 over 24 years.
- **Surface temperature carries a real part of the drought signal.** MODIS cannot provide it consistently over 2000–2026, because both Terra's and Aqua's overpass times drift after 2021.
- **The extra years mostly add wet or near-normal seasons.** In those seasons "always none" is hard to beat.

## Phase 3 summary (Fri 4 Dec, after round 1; SUPERSEDED by the revised summary at the end)
| Track | Question | Result |
|---|---|---|
| C | Does a coarser task (drought or not; season) reveal clearer skill? | Binary: R8 0.697 against 0.579, but 6/11 wins, so not met. Season: R8 is no clearer than VHI. SPEI-12 target: nothing beats "always none". |
| D | Do rainfed-only means help? | No: DR1 0.404 and DR2 0.416, against R8's 0.423. |
| H | Do antecedent climate inputs (carry-over) help? | No: H1 0.367, against R8's 0.423. Climate persistence alone scores 0.123–0.229. |
| A | Does a 24-year MODIS record help, with a fresh test? | No: NDVI-only (forced by overpass drift) scores 0.282 against always none's 0.269. Not met, so the test years stay unscored. |

**Conclusion:**
- None of the routes improves on the frozen R8 or gives a confirmable gain.
- The limits are the label (the SPEI-3 class is mostly a province-month state) and the need for a consistent thermal channel. Model choice and masking are not the limit.
- The frozen R8 remains the project's final model, with its unconfirmed test result.

**Future work, with reasons:**
- a long, consistent thermal record: Landsat 5/7/8 LST back to 1984, at a fixed overpass, but costly at 30 m;
- a label with memory, judged against an outcome rather than SPEI-3: yields (V1) or soil moisture;
- 2004 and 2010 remain untouched test years for any future declared model.

### Coordinator check of the Phase 3 numbers (Fri 4 Dec, after all four runs)
- **Recomputed from the output CSVs, not from the agents' summaries:** every headline number logged above reproduces:
  - C1: 0.697 against 0.579, 6 wins;
  - C2: 0.626 against 0.583, 7 wins;
  - 4-class: 0.423 against 0.302, 8 wins;
  - D: 0.421 against 0.302, 8 wins;
  - H: 0.367 against VHI tuned 0.302, 8 wins;
  - A: 0.282 against always none 0.269, 14 of 20 wins.
- **Track A rows:** the run used 70,623 rows. An independent recount from `cmn_all` (train cells × 24 years, April–October, `n_all` ≥ 20) gives 70,623. The self-test frame had 70,200 rows because its year-block shuffle moves 2026's labels (no October) onto another year. **No deviation.**
- **Track A over the 20 win folds only:**

  | | Macro F1 |
  |---|---|
  | Nested procedure | 0.247 |
  | Always none | 0.200 |
  | VCI fixed | 0.225 |
  | VCI tuned | 0.239 |

  On those folds the best reference is VCI tuned, and the nested procedure beats it in only 11 of 20. The NDVI-only model is about at the level of the vegetation references, not clearly above them.
- **Correction to the Track A reading:** "losing the thermal channel costs more than the extra years gain" was a **hypothesis**. The bridge CV changes sensor, resolution, index and detrending at once. Round 2 below tests it.

### Track A round 2: full VHI on the years with a stable Terra overpass (declared Fri 4 Dec, before any round-2 code or feature; exploratory, reuses Track A folds, so optimistic)
**Why:** only the NDVI-only branch was tried. 2004 and 2010 are still unscored, and the user asked for every route.

**Year tolerance, from view time only** (`M_pull_viewtime.csv`): the April–October mean Terra `Day_view_time` against its 2003–2020 mean (10.975 h).
- **Stable years:** |deviation| ≤ **10 minutes**: 2001–2021 (+7.0 to −2.9 min).
- **Excluded:** 2000 (+14.3 min, early mission) and 2022–2026 (−13.9 to −103.7 min).

**Statistics and features (`s31c_modis_vhi.py`, label-free):**
- **LST:** the mean, SD, min and max per sub-pixel and calendar month come from the **stable statistics years only**: 2001–2021 minus 2004 and 2010, leaving out the row's own year, at least 10 years. LST is not detrended.
- **NDVI:** VCI and `NDVI_z` are taken from `s31b` (detrended).
- **Derived:** TCI, VHI = 0.5 VCI + 0.5 TCI, `VHI_clip` and `LST_TOA_z`.
- **Means, lags and masks:** as in `s31`/`s31b`. Lags or previous-season values that fall in an excluded year (2000) are missing and are filled with the fit mean.

**Training years:**
- 2001–2021 minus 2004 and 2010, giving **19 years**.
- The near-all-none folds among them are 2002, 2005 and 2011, so the win condition runs over **16 folds** and the mean over all 19.
- **Stated in advance:** this loses 2022–2025, including 2025's severe season. The drought content is about the same as Landsat's 11 years, not larger.

**Search (`s36_modis_vhi_search.py`, reusing `s35`'s functions):**
- **Configurations:** MB1–MB6 = MA1–MA6 in form, with `s27`'s five variables (`VHI_clip`, VCI, TCI, `NDVI_z`, `LST_TOA_z`).
- **References:** always none, calendar, **MODIS VHI Kogan** (20/30/40) and **MODIS VHI tuned**, both by sub-pixel majority vote from the round-2 VHI.
- **Rule:** the pass rule against the best of these; on a pass, freeze by best own leave-one-year-out and score 2004 and 2010 once, with refuse-to-rerun guards.
- **If it does not pass:** 2004 and 2010 stay unscored.

**Thermal test (descriptive, after the search):** on the same 19 years and rows, MODIS VHI tuned against MODIS VCI tuned (`s35`'s detrended VCI) in leave-one-year-out. This isolates the thermal channel, with the same sensor, rows and folds.

**Run gate:** the agent writes `s31c` (and may run it, since it is label-free) and `s36` with a self-test. The coordinator reviews and commits before the single run.

### Track A round 2 code review, before the run (Fri 4 Dec)
**`s31c_modis_vhi.py`** (label-free, run):
- **Selftest:** 6 of 6 checks pass. Perturbing the excluded years and the test years leaves the LST statistics unchanged, and with `s31`'s years it reproduces `s31` exactly.
- **TCI** is no longer biased: its season mean is about 48, against 26–40 before.
- **Bridge, 2014–2021, train cells, against Landsat** (cell r | province-month r):

  | Variable | Round 2 | Round 1 |
  |---|---|---|
  | VHI_clip | 0.673 \| 0.784 | 0.653 \| 0.760 |
  | TCI | 0.496 \| 0.662 | 0.459 \| 0.615 |

**`s36_modis_vhi_search.py`:**
- **Selftest:** 13 of 13 checks pass, including the pass-rule boundary at 11/16 wins, the refusal of 2000/2004/2022 rows, the leak tests and the guards.
- **Frame:** 56,244 rows.
- **Shuffled-label nulls:** row shuffle −0.001, year-block shuffle −0.049, against the best reference.
- **Interpretations:**
  - a lag or previous-season value is missing only when its month lies in an excluded year;
  - a valid sub-pixel needs finite VHI, `NDVI_z` and LST z;
  - the thermal comparison's VCI histograms count valid-VCI sub-pixels.

### Track A round 2 result (run once, Fri 4 Dec 02:44; `s36_modis_vhi_search.py`, `outputs/tables/MB_search_*`, `outputs/models/MB_decision.json`)
**Recomputed from `MB_search_nested.csv`:**

| | Macro F1 | QWK |
|---|---|---|
| **Nested procedure, 19 folds** | **0.362** (SD 0.107) | 0.362 |
| MODIS VHI Kogan (best reference) | 0.293 | |
| MODIS VHI tuned | 0.285 | |
| Always none / calendar | 0.282 | |

- **Difference:** **+0.069** against VHI Kogan.
- **Wins:** **13 of 16** win folds (15 of 19 in all). **The declared rule is met.**
- **On the 16 win folds only:** nested 0.351 against VHI Kogan 0.290.
- **This is exploratory.** The round was designed after round 1 on the same Track A years, so the score is optimistic by an unknown amount.
- **Own leave-one-year-out:**

  | MB1 | MB2 | MB3 | MB4 | MB5 | MB6 |
  |---|---|---|---|---|---|
  | 0.3432 | 0.3496 | 0.3689 | 0.3691 | 0.3692 | 0.3537 |

**Freeze choice:**
- The committed code applies "best own leave-one-year-out, first listed on an exact tie", which gives **MB5** (R8 analogue on crop + grass means).
- MB3, MB4 and MB5 lie within 0.0003 of each other. The final model's rule had a 0.001 tie tolerance, which would have given MB3. That tolerance was not written into Track A's rule.
- **The committed code's choice (MB5) is followed.** Overriding the script's output after the scores were seen would be the larger deviation.
- **Only MB5 is scored on the test years.**

### Track A round 2: test reading rule (declared before the thermal run, the freeze and any test label)
**Sets:**
- **Temporal (the headline):** train cells × 2004 + 2010, pooled. 5,922 cell-months with `n_all` ≥ 20.
- **Strict:** test cells × 2004 + 2010. 1,218 cell-months.

**Classes on the scored rows** (labels only, recounted):

| Set | Year | None | Mild | Moderate | Severe |
|---|---|---|---|---|---|
| Temporal | 2004 | 2,504 | 295 | 162 | 0 |
| Temporal | 2010 | 763 | 868 | 1,098 | 232 |
| Strict | 2004 | 502 | 79 | 28 | 0 |
| Strict | 2010 | 129 | 180 | 213 | 87 |

**References on the test sets:**
- MODIS VHI Kogan (20/30/40);
- MODIS VHI tuned (tuned on the 19 training years);
- **always none**;
- **calendar** (the majority class per calendar month over the 19 training years).

The last two are computed from labels after the test, by a small script, because `s36 test` reports only the two VHI references.

**Reading** (pooled macro F1):
- **Confirmed:** MB5 is above **every** reference on **both** the temporal and the strict set.
- **Partly confirmed:** above every reference on the temporal set only.
- **Not confirmed:** otherwise.

QWK, per-class recall and per-month accuracy are reported beside these, descriptive only.

**Consequences:**
- A confirmed MODIS model changes the **reporting only**: the README, the model card and a report note.
- Replacing R8 as the final model, or changing the web layer, stays the **user's decision**.

### Track A round 2: thermal test (descriptive, run once Fri 4 Dec, before the freeze; `MB_thermal.txt`)
**Same sensor, rows and folds** (19 years, 56,244 rows), leave-one-year-out:

| | Macro F1 |
|---|---|
| MODIS VHI tuned | **0.285** |
| MODIS detrended VCI tuned | 0.239 |
| VHI Kogan | 0.293 |
| VCI fixed | 0.235 |

- **Difference:** VHI minus VCI is **+0.046** (SE 0.016).
- **Wins:** VHI is better in 15 of 19 folds, and in 12 of the 16 win folds.
- **Reading:** the hypothesis logged after round 1 is **supported**. The thermal channel carries a real part of the drought signal. Round 1's NDVI-only design is why its search failed.

### Track A round 2: test years 2004 + 2010, scored ONCE (Fri 4 Dec 02:48; `MB_test.txt`, `MB_test_scores.csv`, `MB_test_refs.csv` via `s36b_test_refs.py`)
**Freeze:** MB5 was frozen at 02:47 from a clean tree (code 765cd92; commit b013856), with cut-offs −1.198 / −1.0 / −0.468. The test-row predictions were saved without labels before the test. The freeze was dry-run once in a scratch directory first; there was one real freeze.

**Macro F1 [95% interval] and QWK, pooled over 2004 + 2010:**

| Set | MB5 | VHI Kogan | VHI tuned (15/25/40) | Always none | Calendar |
|---|---|---|---|---|---|
| **Temporal (5,922)** | **0.398** [0.263, 0.503], QWK 0.667 | 0.279, QWK 0.257 | 0.289, QWK 0.273 | 0.178 | 0.178 |
| **Strict (1,218)** | **0.330** [0.223, 0.414], QWK 0.693 | 0.248, QWK 0.300 | 0.291, QWK 0.340 | 0.171 | 0.171 |

- **Declared reading: CONFIRMED.** MB5 is above every reference on both the temporal and the strict set.
- **Per year (macro F1):**

  | Year | Temporal | Strict |
  |---|---|---|
  | 2004 | 0.451 | 0.451 |
  | 2010 | 0.401 | 0.312 |

**Caveats, stated with the result:**
- **The intervals overlap.** On the temporal set MB5's interval [0.263, 0.503] overlaps VHI Kogan's [0.217, 0.326]. Two years have little power.
- **Severe is missed.** Severe recall is 0.004 (temporal) and 0.000 (strict): 232 + 87 severe cell-months in 2010.
  - The gain comes from "none" (recall 0.86 against 0.79–0.81) and "mild" (0.58 against 0.18–0.37). Moderate is 0.19 against 0.06–0.12.
  - In practice the model separates normal from mildly dry months well and under-calls severe drought.
- **Optimistic in CV, honest here.** Round 2 was designed after round 1 on the same folds, so its CV estimate (0.362, a per-fold mean) is optimistic. This test is the first untouched evidence for it. Per year it scored 0.451 (2004) and 0.401 (2010) on the temporal set.
- **Different setting from R8.** This is a different sensor (MODIS, about 250 m to 1 km), different years (2001–2021) and different test years from R8. It does not change R8's 2021–22 result.

**Consequence, as declared:** the reporting changes (README, model card, report note). Whether MB5 replaces R8 as the final model or as the web layer is **the user's decision**.

### Track A round 2: test detail (DESCRIPTIVE, added after the single test; `s36c_test_detail.py`, `MB_test_detail.*`)
Nothing was refitted. The pooled VHI reference numbers were re-derived from the sub-pixel VHI and equal `MB_test_scores.csv`.

**Per year (macro F1):** MB5 is above every reference in every year and set.

| Year, set | MB5 | VHI Kogan | VHI tuned | Always none |
|---|---|---|---|---|
| 2004 temporal | 0.451 | 0.304 | 0.294 | 0.305 |
| 2004 strict | 0.451 | 0.247 | 0.334 | 0.301 |
| 2010 temporal | 0.401 | 0.235 | 0.262 | 0.102 |
| 2010 strict | 0.312 | 0.213 | 0.269 | 0.087 |

**Per month (temporal; modal = most common class among the cells):**
- **2004:** April–August are right. In September the model calls "mild" while the truth is "none" (accuracy 0). In October the truth is "mild" and the model gets 0.61.
- **2010, the mild and moderate months:** June and July are mostly right (0.42 and 0.66). May is moderate and the model says mild (0.01).
- **2010, the severe months:**
  - In August the truth is mild and the model says severe (0.00).
  - In September the truth is severe and the model says moderate (0.45 temporal, 0.00 strict).
  - The model's severe call lands one month early. That is why severe recall is about 0.
- **2010 April and October:** right (0.74, 0.98).

**Temporal confusion (rows true, columns MB5; 0 severe … 3 none):**

| True \ MB5 | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 0 | 1 | 231 | 0 | 0 |
| 1 | 123 | 238 | 898 | 1 |
| 2 | 268 | 63 | 673 | 159 |
| 3 | 31 | 3 | 431 | 2,802 |

**Reading:** like R8, MB5 is a province-month classifier. It gets the dry or wet state of most months right and misplaces the peak of the 2010 drought by about one month.

## Phase 3 summary, revised (Fri 4 Dec, after Track A round 2; supersedes the summary above)
| Track | Result |
|---|---|
| C (binary or seasonal scoring) | Not met. Binary R8 0.697 against 0.579, but only 6 of 11 years better |
| D (rainfed means) | No gain over R8 (0.404 / 0.416 against 0.423) |
| H (antecedent climate) | No gain (0.367); climate persistence alone scores 0.123–0.229 |
| A round 1 (MODIS, NDVI only) | Not met (0.282 against 0.269) |
| **A round 2 (MODIS full VHI, stable-overpass years 2001–2021)** | **CV 0.362 against 0.293 (13/16). Test 2004 + 2010, scored once: 0.398 / 0.330 against 0.289 / 0.291. CONFIRMED by the declared reading, above every reference in every year and set. Severe drought missed; intervals overlap** |
| Thermal test | MODIS VHI beats detrended VCI by +0.046 (15/19 years) on the same rows |

**Conclusion:**
- **What helped:** a longer record with a **consistent thermal channel**.
- **What did not:** re-scoring, pixel masks and climate memory, on Landsat.
- **R8 is unchanged.** Its 2021–22 result still stands, and MB5 is a different sensor, years and test.
- **Test years now spent:** **2004 and 2010**, as well as 2021–22. Any further model has no untouched test years in the record.
- **Still the user's decision:** whether MB5 replaces R8 or gets maps and a web layer. No MB5 maps exist yet.

**Decision (user, Fri 4 Dec):**
- **R8 stays the final model.** The web map is unchanged.
- **MB5 is documented only**, as an additional confirmed result: spec, README, model card and report 7.7. No MB5 maps or web layer will be made.
