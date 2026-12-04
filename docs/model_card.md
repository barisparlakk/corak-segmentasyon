# Model card: ÇORAK final drought model (R8)

> Frozen Thu 3 Dec 2026, 23:47 (code commit `441d655`; model commit `3a13081`). Files: `outputs/models/final_model.joblib` and `final_model.json`. Each decision below, and when it was made, is logged in `docs/spec.md` ("Exploratory search E" and "Final model").

## Summary

| | Macro F1 | QWK |
|---|---|---|
| **Test years 2021–22, temporal test set (scored once)** | **0.207** [0.055, 0.325] | 0.100 [−0.395, 0.508] |
| Same set: VHI with tuned cut-offs / Kogan VHI 40-30-20 | 0.215 / 0.242 | 0.001 / 0.023 |
| **Test years, strict test set (test cells × 2021–22)** | **0.197** [0.043, 0.322] | 0.112 [−0.377, 0.514] |
| Same set: VHI tuned / Kogan VHI | 0.223 / 0.274 | 0.103 / 0.132 |
| Cross-validation: nested estimate of the whole selection (11 leave-one-year-out folds) | 0.392 (fold SD 0.134; better than VHI tuned in 8/11 folds; paired difference +0.091, SE 0.034) | 0.414 |
| Cross-validation: VHI tuned, same folds | 0.302 | 0.224 |
| Cross-validation: the model's own leave-one-year-out score (optimistic, best of 31) | 0.423 | 0.428 |

**Bottom line:** the model beats VHI clearly in cross-validation, but not on the two held-out years, where it is slightly below both VHI rules (the intervals overlap widely). It is delivered as an **experimental** layer. The reference drought classification of ÇORAK remains VHI.

## Intended use
- **Use it for** a monthly SPEI-3 drought class (severe / moderate / mild / none) for Malatya province from satellite data alone, April–October, at the 0.05° (~5 km) climate-cell scale, for exploration and teaching. On the web map it is the "Model tahmini (deneysel)" layer.
- **Do not use it for:**
  - the drought status of a single field or a single cell (see the limits below);
  - official drought declarations or insurance;
  - other provinces;
  - months outside April–October.

## What it predicts
- **Class:** the SPEI-3 class of a climate cell-month: 0 severe (< −1.5), 1 moderate (−1.5 to −1.0), 2 mild (−1.0 to −0.5), 3 none (≥ −0.5). SPEI-3 is computed from CHIRPS precipitation and Hargreaves PET from ERA5-Land, with 1991–2020 as the reference period.
- **Model score:** a predicted SPEI-3 value, turned into a class with three cut-offs. The score is strongly shrunk towards the mean. For example, in June 2021 the province mean predicted −1.13 against a true −2.88. Use the class, not the score as an SPEI-3 value.

## Model
- **Form:** score = 0.5 × province part + 0.5 × cell part. Both parts are ridge regressions (α = 10) on standardised inputs, with missing inputs replaced by the training mean.
- **Province part (R2):** predicts the province-month mean SPEI-3. It has 20 inputs:
  - province means (non-buffer sample pixels) of VHI, VCI, TCI, NDVI z and LST z, in month t, t−1 and t−2;
  - the previous season's (April–October) province means of the same 5 variables.
- **Cell part (R6):** predicts the cell's SPEI-3 from 30 inputs: the cell means and the province means of the 5 variables at t, t−1 and t−2.
- **Cut-offs:** −1.060, −0.871 and −0.547. They were tuned for macro F1 on leave-one-year-out out-of-fold scores of the 11 training years.
- **Inputs are satellite only:** Landsat 8/9 NDVI and TOA land surface temperature, with their VCI, TCI and VHI, from `features.csv.gz`. There is no precipitation, temperature reanalysis, soil moisture or SPEI among the inputs. A test asserts this.
- **What the model is in practice:** a province-month classifier.
  - Spread of the predicted score between province-month means: SD 0.90. Mean spread within a month: SD 0.04.
  - On average 97% of cells get the month's modal class, and 67% of months have a single class across the province.
  - The cell inputs barely move the prediction.

## Training data
- **Rows:** 33,642 training cell-months: training cells × the training years 2014–2020 and 2023–2026, with at least 5 valid vegetation pixels. These are the same rows as the VHI baselines in `s13_eval.py`.
- **Not used for fitting:** the test years 2021–22 and the spatial test cells.
- **Label table:** `data/climate/labels_cell_month.csv`, the original labels. They were built from spatially smoothed ERA5-Land temperatures; see the limits.

## Evaluation
- **Scoring unit:** the `s13` cell-month (majority vote, at least 5 pixels). Metrics are macro F1 over the classes present and quadratic weighted kappa. The bootstrap resamples whole year-months (1,000 draws).
- **Cross-validation:** leave-one-year-out over the 11 training years, with the same folds and rows as every Phase 1 and Phase 2 model.
  - **Round 3** recomputed the four references (always none, calendar, VHI Kogan, VHI tuned) on the pixel rows and asserted them against `A_v2_cv_folds.csv`.
  - **Rounds 1–2** read VHI tuned from that file and asserted only the row count (33,642). Round 3's control T8 reproduced round 2's R8 in every fold, which ties them to the same rows and folds.
- **Honest CV number:** 0.392 is the nested estimate. For each held-out year, the configuration with the best inner score among all 31 is chosen on the other 10 years, and that choice is scored on the held-out year. The model's own score, 0.423, is optimistic: it is the best of 31.
- **Test, once:**
  - **Temporal test set:** training cells × 2021–22, 6,216 cell-months, 14 year-months.
  - **Strict test set:** test cells × 2021–22, 1,261 cell-months.
  - **Timing:** the model, its cut-offs and its test predictions were committed before any test label was read. They were not changed afterwards.
- **Test per month** (`outputs/tables/final_test_months.csv`):
  - **June–July 2021**, the severe drought: right (accuracy 0.99 and 0.58).
  - **April–May 2021:** missed, because the vegetation had not responded yet.
  - **August–October 2021:** stays dry after the rain returned.
  - **June–August 2022:** predicted dry while SPEI-3 was wet, at accuracy 0.00–0.14. This is the carry-over effect found in V3: the vegetation still showed 2021's drought.

## Known limits
1. **Label scale.** A 5 km climate index is compared with 30 m vegetation. Within a month, VHI and SPEI-3 hardly agree between cells (r ≈ 0.01), so no satellite model can learn the cell pattern. The model's skill is province-wide timing: which months were dry.
2. **Carry-over.** Vegetation integrates longer than 3 months of water balance. After a drought year (2021), the model calls a wet SPEI-3 season dry (2022). Soil moisture (V3) agrees with the vegetation, not with SPEI-3.
3. **Irrigation.** Irrigated orchards and fields stay green in a meteorological drought. They are inside the vegetation mask, and nothing in the model separates them.
4. **April 2025 frost.** The 10–12 April frost damaged fruit trees, so VHI fell in April–May 2025. The model reads this as drought: the 2025 season is entirely "severe" on the map.
5. **`s02` temperature smoothing.** The labels the model was trained and tested on come from spatially smoothed ERA5-Land temperatures. A native-temperature rebuild (`labels_native_cell_month.csv`) was used only as a Phase 2 sensitivity check: SPEI-3 r = 0.995, and 92.1% of classes are unchanged. Every Phase 1–2 conclusion stands except V2's between-cell reading. The final model was not re-scored on the native labels.
6. **Short record and a small test.**
   - There are only 13 seasons, and the test covers 14 year-months.
   - The test intervals are wide: macro F1 ±0.13.
   - The CV estimate varies a lot between years (fold SD 0.13).
7. **Thermal band.** The LST is from uncorrected TOA band 10. Scene-edge weather effects remain in the monthly inputs, and a per-scene correction did not help (Phase 1).
8. **Missing inputs.** 34.6% of product cell-months have at least one input replaced by its training mean, mostly in April and May: their VHI, VCI and TCI lags fall in March or February, and VHI exists only from April (March has NDVI and LST z only).

9. **Phase 3** (4 Dec; `docs/spec.md` "Phase 3"):
   - **Did not improve on R8:** a binary or seasonal task, rainfed-only means, and antecedent climate inputs.
   - **A separate MODIS model, MB5, was confirmed on untouched test years.** It uses full VHI on the stable-overpass years 2001–2021. On 2004 + 2010 it scored 0.398 temporal and 0.330 strict, against the best reference's 0.289 / 0.291, but it misses severe drought.
   - **Decision (4 Dec): R8 remains the final model and this card describes it.** MB5 is documented only; its files are `outputs/models/MB_final.*`, and it has no maps or web layer.

## Search history (how this model was found)
- **The declared candidates did not pass:**
  - Phase 1–2 declared XGBoost and Random Forest: best CV 0.29.
  - The deep models D1–D3: CV 0.256–0.282.
  None passed VHI tuned at 0.302.
- **Exploratory search E,** asked for by the user on 3 Dec, ran in three rounds with **31 configurations** in total. Each configuration list was declared before it ran.
  - **Round 1:** 9 VHI score rules and 5 models: nested 0.372 (7/11 folds).
  - **Round 2:** 8 month-free ridge variants: nested 0.392 (8/11).
  - **Round 3:** 9 configurations designed after rounds 1–2: logistic, anomaly, smoothing, longer lags, inner α and blends. Nested 0.426 (9/11), but no configuration beat R8.
  - "PASSED" in `E3_search_summary.txt` applies the CV pass rule to an exploratory round. It is not a confirmation.
- **The final selection** used a rule declared in advance: the best own leave-one-year-out score among all 31, with ties going to the configuration listed first. It picked **R8**. Its control copy T8 scored identically.
- **The test,** scored once, did not confirm the CV gain. With 31 configurations tried on the same 11 years, part of the CV gain is selection on noise. The size of that part is unknown.

## Reproduce
```bash
make setup && make test                  # environment and tests (data-free tests run on a fresh clone)
cd src && python s28_final_model.py product   # maps and CSV from the frozen model (needs data/features, data/dl)
```
`select` can be re-run. `freeze` and `test` refuse to run again: the test years were used once.
