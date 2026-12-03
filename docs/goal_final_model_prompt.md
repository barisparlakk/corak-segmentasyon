Finalize ÇORAK's drought model as a finished, defensible product by 09:00 tomorrow. Work unattended: never ask me anything, make the call yourself and log it in docs/spec.md. Commit locally after each step. Do not push.

CONTEXT (read first: docs/spec.md, especially Phase 2, D1–D3 and "Exploratory search E"; docs/plan_phase2.md; src/s13_eval.py; src/s27_search.py; README.md)
- Label: SPEI-3 class per 0.05° cell-month, April–October 2014–2026. Scoring is s13 macro F1 and QWK on the 33,642 training cell-months (cells with at least 5 valid pixels), over 11 leave-one-year-out folds.
- Baseline: VHI tuned, CV macro F1 0.302. D1–D3 deep models all failed (0.256–0.282).
- Exploratory search E (s27_search.py): ridge regressions of SPEI-3 on province-month satellite means with lags, plus a cell term, with cut-offs tuned out of fold. Nested CV: round 1 0.372 (7/11 folds), round 2 0.392 (8/11; the 2026 win has no skill). Not confirmed on held-out years.
- The test years 2021–22 have never been scored for any v2, D or E model. They may be scored exactly once, in step 3.

HARD RULES
1. Declare before running. Every new test, configuration list or selection rule goes into docs/spec.md and is committed before it runs. Each declared run happens once. Log deviations; never hide them.
2. Inputs are satellite only: features.csv.gz and products derived from it. No CHIRPS, ERA5, soil moisture or SPEI of any month or cell as an input. No features_v1. Use the current labels (labels_cell_month.csv).
3. Never look at 2021–22 labels or scores before the final model is frozen and committed. After the test score is seen, change nothing about the model.
4. Every CV run must reproduce the four references (always none, calendar, VHI Kogan, VHI tuned) exactly against outputs/tables/A_v2_cv_folds.csv. Assert this.
5. Run long jobs with `nohup caffeinate -i ... &`, logging to outputs/tables/. Wait with a background watcher, not by polling.
6. Keep local-only files out of git: data/validation/yields_*, docs/plan_advisor_feedback.md, docs/sources/, data/dl/. No co-author or attribution lines in commits.
7. If time runs short, work in this priority order and report what was not reached: steps 1–3, then 4, then 5, then 6.

STEPS
1. ROUND 3, a focused improvement search (exploratory). Declare at most 12 month-free configurations, then run them with the same nested LOYO, out-of-fold cut-offs and inputs as rounds 1–2. Candidates to choose from:
   - (a) ordinal or multinomial logistic regression on the province features;
   - (b) the cell term as an anomaly (cell minus province VHI, NDVI z, LST z), to target within-month skill;
   - (c) spatial smoothing of the cell term over neighbouring cells;
   - (d) previous-season and lag-3 to lag-5 province features (carry-over, motivated by V3);
   - (e) ridge alpha chosen by inner CV instead of fixed;
   - (f) blends of the best province and cell models.
   Report its nested score, and state that round 3 was designed after rounds 1–2.
2. FREEZE. Declare a selection rule before running it, for example: the configuration with the best inner LOYO macro F1 over all 11 training years among every configuration from rounds 1–3, ties broken by the simpler model. Also run the nested CV of that whole selection procedure, so the final model has an honest CV estimate. Fit the chosen model and its cut-offs on all 11 training years. Write outputs/models/final_model.json with the configuration, features, coefficients or file, cut-offs, training years and git commit. Commit.
3. TEST, once. Score the frozen model on the temporal and strict test sets with s13 score_table (bootstrap 95% intervals), beside VHI Kogan and VHI tuned from baseline_scores.csv, and log the result in the spec as it comes, good or bad. Add a per-month table for 2021 and 2022: this shows whether the model handles the 2022 carry-over case.
4. PRODUCT. Write src/s28_final_model.py: it predicts the SPEI-3 class and the predicted SPEI-3 value for every cell-month, April–October 2014–2026, with the frozen model.
   - Write monthly and seasonal class COGs on the 0.05° grid, with embedded colour tables and .qml styles like the existing spei3_*_class.tif, to outputs/maps/model_*.tif. Also write a CSV.
   - Add a "Model tahmini" layer (season and month) to web/ via build_tiles.py, plus a Turkish note giving the CV and test scores and the main limits.
   - Rebuild and verify in the browser pane: the layer loads for several months, the legend is right, and a cell click shows the model next to VHI and SPEI-3. Take screenshots.
5. ENGINEERING.
   - requirements.txt pinned from the venv.
   - A Makefile or run script with targets for the Phase 2 steps and the final model.
   - tests/ with pytest: fast_f1 against s13 metrics, cut-off tuning, the VHI formula and its 5-year rule, the GRU no-future-leak property, a final-model reload that reproduces the frozen cut-offs and test predictions, and no satellite-forbidden inputs in the final feature list.
   - All tests pass. The README setup works from a fresh clone (git clone into the scratchpad, create the venv, run pytest).
6. DOCUMENTS.
   - docs/model_card.md: intended use, inputs, training data, evaluation (CV and test with intervals), known limits (5 km climate label against 30 m vegetation, skill mostly province-wide not within-month, irrigation, the April 2025 frost, the s02 temperature-smoothing caveat), and the search history with the number of configurations tried.
   - README: a final-model row in the results table, and the products.
   - Turkish report chapter docs/rapor/07_nihai_model.md, written from the spec.
   - Update docs/plan_phase2.md.

DONE WHEN all of these hold:
- Round 3 and the selection rule were declared and committed before they ran.
- final_model.json is committed.
- The test score was computed exactly once and is logged in the spec.
- The model maps exist, and the web map shows the "Model tahmini" layer, verified in the browser pane.
- pytest passes and the fresh-clone check passes.
- The model card, README and report chapter are updated.
- The git tree is clean, everything is committed locally and nothing is pushed.
- A final summary in the chat lists: CV and test scores against VHI, what improved, what didn't, and anything skipped.
Stop at 09:00 even if unfinished, commit, and report what was not reached.
