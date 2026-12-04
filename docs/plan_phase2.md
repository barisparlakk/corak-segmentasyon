# ÇORAK phase 2: plan to finish by Fri 18 Dec 2026

**Revised Sun 29 Nov.** This file is the single schedule for phase 2. It folds in the decisions from `docs/plan_advisor_feedback.md` (27 Nov):
- The written **project report is now required**, not "only if asked".
- **Advisor meetings are on Fridays.** They fall on 4, 11 and 18 Dec, and each is presented from the web map UI (user decision, 1 Dec), prepared by Thursday evening.

The advisor-feedback file keeps the base-map research notes (Parsel Sorgu, formats, portals) that feed the report.

## Context
The 5-day sprint (23–27 Nov) is done. It produced:
- SPEI-3 labels and a frozen split
- Landsat and Sentinel-2 features
- the VHI baseline
- LOYO-CV for XGBoost and RF; none beats VHI tuned at 0.30 macro F1
- 400 COG maps and a QGIS project
- the advisor deck v4

Everything is in `docs/spec.md`, and all local data is on disk: `data/features` 0.9 GB, `data/ref` 0.6 GB, `outputs/maps` 1.2 GB.

**Deliverables:**
1. A **final presentation** covering the whole project, on Fri 18 Dec (confirmed by the user, 29 Nov).
2. A **written project report** in Turkish. It has a base-map chapter (sources, formats, Parsel Sorgu) plus the project chapters. Its deadline and format are not known yet (user, 29 Nov), so ask the advisor on Fri 4 Dec.
3. A **hosted web map** for viewing the products.
4. **Weekly progress decks**, "what I added this week", for 4 and 11 Dec.
5. **Two research tracks:**
   - Validation of what works: seasonal VHI and the 2022 puzzle.
   - New deep-learning models in the same fair CV.

**Rules carried over from the sprint:**
- Every new test and candidate is declared in the spec *before* it is run. The Phase 2 declarations were written Sun 29 Nov, before any validation data was downloaded.
- 2021–22 stay unscored unless a candidate passes the existing pass rule: mean CV macro F1 at least +0.03 over the best reference, and better in at least 2/3 of folds.
- Commits get no co-author trailers.
- **The GitHub repo is public.** Nothing third-party is pushed without the user's OK; that includes the TKGM PDFs in `docs/sources/`.

## Constraints
- **Earth Engine:** 150 EECU-h for December. The quota resets Tue 1 Dec, and there are no EE calls before then. Budget:

  | Use | EECU-h |
  |---|---|
  | ERA5-Land soil moisture and validation pulls | ~10 |
  | Optional deep-learning chips | ≤ 60 |
  | Reserve | ≥ 80 |

  The web map uses no EE. On 1 Dec, first cancel the stale queued `s17` exports (`ee.data.listOperations`), then measure the cost of the first job before committing the rest.
- **No CDS account:** `cdsapi` and `~/.cdsapirc` are both missing, so soil moisture comes from EE `ECMWF/ERA5_LAND/MONTHLY_AGGR`, reusing the grid code in `s02`.
- **Small sample:** about 76 independent training year-months and 13 seasons. Deep learning probably hits the same label ceiling as RF and XGBoost. The plan says this up front and will report a negative result honestly.
- **Compute:** Colab T4/L4/A100 for deep learning, M2 Air for everything else. `torch` is not in the local venv; install it, or use Colab.

## Schedule

### Week 1: 29 Nov – 4 Dec (validation, report base-map chapters, web map v1)
| Day | Work |
|---|---|
| **Sun 29 Nov** (early start, no EE) | Reconcile this plan. Declare V1–V3 and D1–D3 in the spec. Check data availability: district polygons, TÜİK district yields, soil moisture route. Start the `web/` prototype from the local COGs. |
| **Mon 30 Nov** (EE restricted) | `s23_validation_data.py`: district polygons, then per-district seasonal VHI and SPEI-3 from local files. Get the yield table; if TÜİK needs a manual download, the user does it. **Report:** draft chapters 4 (formats) and 5 (ÇORAK files, read from disk). Neither needs EE nor the advisor's answers. |
| **Tue 1 Dec** | *Done early on Mon 30 Nov: no s17 exports were queued, the soil-moisture pull, both MEDAS exports and V1 (result in `docs/spec.md`). Tue 1 Dec is now free: check the quota reset, then start V2/V3.* Cancel the s17 exports and check quota. Pull ERA5-Land soil moisture via EE, measuring one month first. **Before V1:** export the MEDAS dry/irrigated (Kuru/Sulu) wheat and barley table and the apricot yields. Then run **V1** (`s24_validation.py`). |
| **Wed 2 Dec** | *Done early on Tue 1 Dec: V2 and V3 run and logged; web map v1 has download references for every layer (30 m COG + .qml) and a validation note. Hosting is still open (26 MB, 211 files): the user decides.* Run **V2** and **V3**, and log the results in the spec. Build **web map v1**: seasonal VHI and SPEI-3 class layers, year slider, legend. |
| **Thu 3 Dec** | *User decision (1 Dec): no slide deck for the weekly meetings; the user presents from the web map UI. The web map takes deep links (`?v=vhi&s=season&y=2022`) for the demo.* Buffer for V1–V3. Commit week 1. ~~Progress deck 1, ready by evening:~~ V1–V3 results, the web map link, report outline, open questions. |
| **Fri 4 Dec** | *Started early on Tue 1 Dec: meeting notes and demo links are in the local advisor notes; the Parsel Sorgu session is done (user picked the parcel and downloaded the GeoJSON) and report chapter 3 is drafted. Left for Friday: the meeting itself and recording the advisor's answers.* **Advisor meeting 1.** Ask him: what ".cat" meant (the user doesn't know, probably not a file extension), and the report's deadline and format. Afterwards, the Parsel Sorgu session with the user (agreed 29 Nov) for report chapter 3: the user accepts the terms in the browser. |

**Validation tests:** declared in the spec, section "Phase 2", Sun 29 Nov.
- **V1:** VHI against district yields.
- **V2:** VHI against ERA5-Land soil moisture.
- **V3:** is 2022 a carry-over year?

### Week 2: 7 – 11 Dec (deep learning, web map v2, report)
| Day | Work |
|---|---|
| **Mon 7 Dec** | *Done early on Thu 3 Dec: the mechanics were declared in the spec first, then `s25_dl_dataset.py` was built and passed every check (references equal in all 11 folds). Training runs locally on the CPU (~30 min for the whole CV), so no Colab notebook.* `s25_dl_dataset.py`: per-pixel monthly sequences from `features.csv.gz`, with LOYO folds identical to `s15`. Set up the Colab notebook. |
| **Tue 8 Dec** | *Done early on Thu 3 Dec: D1 0.257 and D2 0.256 against VHI tuned 0.302, so neither passes. D3 probe: 10.8 EECU-h, so go.* Train D1 and D2 in the 11-fold LOYO-CV (`s26_dl_models.py`), scored through `s13_eval.py`. D3 go/no-go: measure EE chip cost on one month. |
| **Wed 9 Dec** | *Done early on Thu 3 Dec: D3 0.282, so it does not pass. No deep model passed. An exploratory search, asked for by the user, found a lead of about +0.07 (see the spec). The test years were not scored.* D3 only if it was a go. **Kill date: end of Wed 9 Dec.** Whatever has not passed by then is reported as is. |
| **Thu 10 Dec** | *Done early on Thu 3 Dec: no declared candidate passed, so nothing was scored on the test set. Web map v2 adds the soil-moisture series and the deep-learning note. No progress deck (decision 1 Dec).* If a candidate passes, score it **once** on the strict test set. Log everything in the spec. Build web map v2. **Progress deck 2, ready by evening.** |
| **Fri 11 Dec** | *README results table done early on Thu 3 Dec. Still open: the meeting, the research freeze and report chapters 1–3 and 6.* **Advisor meeting 2. Research freeze.** README results table, commit, deck figures (`docs/sunum/make_figures.py`). **Report:** chapters 1–3 and 6 (base map), using the meeting feedback. |

**Deep-learning candidates:** declared in the spec, section "Phase 2", Sun 29 Nov.
- **D1:** per-pixel model.
- **D2:** per-cell model.
- **D3:** patch CNN, optional.

**Web map** (`web/`, MapLibre GL, a static site):
- **Map layers:** reproject to EPSG:3857 and render web-resolution PNG overlays (90 m) from the existing COGs:
  - 13 seasonal VHI maps and 13 SPEI-3 season-class maps;
  - 91 monthly VHI maps and 91 monthly SPEI-3 class maps.
- **Data per cell:** a small JSON with each of the 597 cells' monthly VHI mean and SPEI-3. Clicking a cell shows its time-series chart.
- **Extras:** layer switch, year/month slider, legend in Turkish, a note on the 2025 frost, and download links to the full 30 m COGs.
- **Hosting:** a Claude artifact or GitHub Pages. Decide on Wed 2 Dec, from the total size.

**Final model** (done overnight Thu 3 → Fri 4 Dec; brief: `docs/goal_final_model_prompt.md`):
- **Done:**
  - E round 3 (nested 0.426, no configuration beats R8);
  - the declared selection chose **R8** (nested CV of the selection 0.392);
  - the model was frozen, then scored **once** on 2021–22: 0.207 temporal and 0.197 strict, against VHI tuned 0.215 / 0.223 and Kogan 0.242 / 0.274. **Not confirmed.**
- **Products:** `s28_final_model.py product` writes 91 monthly and 13 season maps plus a CSV. The web map has the "Model tahmini (deneysel)" layer and class strips in the cell chart.
- **Engineering and documents:**
  - pytest (16 tests), `requirements.txt` and `requirements-lock.txt`, and a `Makefile`; the fresh-clone check passed;
  - `docs/model_card.md` and report chapter 7 (`docs/rapor/07_nihai_model.md`).
- **For the Fri 4 Dec meeting:** present the final model as "best in CV, not better than VHI on the test years". The deep links `?v=model&s=month&y=2021&m=7` (right) and `&y=2022&m=7` (carry-over, wrong) show both cases.

**Phase 3: every route to better scores** (Fri 4 Dec, 00:30–02:30, parallel subagents; `docs/spec.md` "Phase 3"):
- Tracks C (binary and seasonal scoring), D (rainfed means), H (antecedent climate) and A (24-year MODIS record with fresh test years 2004 and 2010) were each declared, then run once.
- None improves on R8 or meets its rule, so 2004 and 2010 stay unscored.
- MODIS LST is unusable after 2021 because the Terra and Aqua overpass times drift.
- Track A round 2 (full VHI on the years with a stable Terra overpass, 2001–2021) met its rule in CV (0.362 against 0.293). Scored once on 2004 + 2010, it was **confirmed**: 0.398 / 0.330 against 0.289 / 0.291. Severe drought is still missed.
- **Decision (user, 4 Dec): keep R8 as the final model; MB5 is documented only** (no MB5 maps or web layer).

### Week 3: 14 – 18 Dec (delivery)
| Day | Work |
|---|---|
| **Mon 14 Dec** | **Report:** the project chapters (problem, data, labels and split, VHI baseline, ML/DL results, validation, maps, limits), written from `docs/spec.md`. |
| **Tue 15 Dec** | **Final deck** in Turkish covering the whole project. Follow the style feedback: plain cards, editorial tables, no stripes or pills. Add a web map demo slide or QR code. |
| **Wed 16 Dec** | Finish the deck and the report. Save the deck snapshot to `docs/sunum/v5` and export the report. |
| **Thu 17 Dec** | Rehearse. Check the web map end to end. Fresh-clone check of the README setup (first done Fri 4 Dec: `make setup && make test`). Final commit and tag `v1.0`. |
| **Fri 18 Dec** | **Final presentation / advisor meeting 3.** |

## Critical files
- **New scripts:**
  - `src/s23_validation_data.py`, `src/s24_validation.py`: reuse `config.py` (`cell_rc`, grids) and the local COGs.
  - `src/s25_dl_dataset.py`, `src/s26_dl_models.py`: reuse the `s13_eval.py` scoring and the `s15_models.py` fold, reference and pass-rule logic.
  - `web/` with `build_tiles.py` (rasterio and PIL, reading `outputs/maps/`), `index.html` and `cells.json`.
- **Updated:**
  - `docs/spec.md`: Phase 2 section first, then results.
  - `README.md`
  - `docs/sunum/make_figures.py`
  - the memory file `corak-project.md`
- **Report:** `docs/rapor/`, Markdown chapters, exported at the end.

## Verification per milestone
- **Thu 3 Dec:**
  - V1–V3 tables exist in `outputs/tables/validation_*`.
  - The spec has the results with dates.
  - Web map v1 loads all 13 seasons in the in-app browser.
  - Progress deck 1 exists.
- **Thu 10 Dec:**
  - The `D*_cv_folds/summary.csv` files exist.
  - Each candidate has a pass or fail decision.
  - The reference scores match the v2 run exactly (VHI tuned 0.302). This is the check that the folds are the same.
- **Thu 17 Dec:**
  - In the browser pane, the web map loads every layer and the cell click opens a chart.
  - The deck renders and its v5 snapshot is saved.
  - The report is exported.
  - The README steps work in a fresh venv.
  - The git tree is clean and tagged.
