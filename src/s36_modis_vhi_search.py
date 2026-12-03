"""Phase 3, Track A round 2: search on full MODIS VHI, stable-overpass years 2001-2021 (EXPLORATORY: reuses Track A's
folds, so optimistic). Declared in docs/spec.md, "Track A round 2: full VHI on the years with a stable Terra overpass".

Reuses s35_modis_search's functions (model_pred / fit_apply with an explicit variable list, the sub-pixel histogram
vote and VCI/VHI tuning, labels, guards, fit_parts / predict_score); s35 is not edited. Inputs: s31c's
data/modis/cmv_{all,cg,rf}.csv.gz and vhi2_subpixel.npz (label-free); labels: labels_long_cell_month.csv.

Training years: 2001-2021 minus 2004, 2010 (19). Rows: training cells x those years with n_all >= 20 valid 'all'
  sub-pixels (s31c: VHI, NDVI_z and LST z finite); the scored unit is also the fitting unit; no 2004/2010 and no
  2000 / 2022-2026 row is ever in the search frame (asserted).
Configurations MB1-MB6 = MA1-MA6 (s35) with s27's five variables (VHI_clip, VCI, TCI, NDVI_z, LST_TOA_z):
  MB1 province ridge lags 0-2 + pp_; MB2 cell ridge c_ + p_ lags 0-2; MB3 = 0.5 MB1 + 0.5 MB2; MB4 province ridge
  lags 0-5 + pp_; MB5 = MB3 on cg means; MB6 = MB3 on rf means. Ridge alpha 10; cut-offs by s27.tune on inner
  out-of-fold predictions (s27.fit_apply form).
References per outer fold (fitted on the 18 other years): always none; calendar; MODIS VHI Kogan (20/30/40) and MODIS
  VHI tuned (10..60 step 5, s15 loop), both by s13.vote over the sub-pixel VHI_clip (uint8 floor).
Nested LOYO over the 19 years; inner = mean macro F1 (s27.fast_f1) of LOYO over the other 18; highest inner selected,
  first listed on a tie. Pass rule: nested mean >= best reference mean (19 folds) + 0.03 AND strictly better than it in
  >= 2/3 of the 16 folds that are not near-all-none (2002, 2005, 2011 out of the win count only, so 11 wins needed);
  the 19-fold win count is reported. Freeze rule (on a pass): best own 19-fold LOYO mean, first listed on a tie.

  python s36_modis_vhi_search.py selftest   synthetic / shuffled-label checks only, timings, run estimate
  python s36_modis_vhi_search.py run        -> outputs/tables/MB_search_{inner,outer,nested}.csv, MB_search_summary.txt,
                                            outputs/models/MB_decision.json (refuses to rerun)
  python s36_modis_vhi_search.py freeze     only if MB_decision.json says passed -> outputs/models/MB_final.{joblib,json},
                                            outputs/tables/MB_test_predictions.csv WITHOUT labels (refuses once
                                            MB_test_scores.csv exists)
  python s36_modis_vhi_search.py test       2004 + 2010 once (temporal = train cells, strict = test cells) vs MODIS VHI
                                            Kogan and VHI tuned (tuned on the 19 years) -> MB_test_scores.csv, MB_test.txt
  python s36_modis_vhi_search.py thermal    descriptive, after run: LOYO MODIS VHI tuned vs MODIS detrended VCI tuned
                                            (s35's) on the same 19 years and rows -> MB_thermal.txt (refuses to rerun)
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_ARGV = list(sys.argv)
sys.argv = [sys.argv[0], "lib"]
import s35_modis_search as A  # noqa: E402  (imports s27 with its own argv swap)
sys.argv = _ARGV
from config import SPEI_CUTS  # noqa: E402
from s13_eval import metrics, score_table, vote  # noqa: E402

S = A.S
TAB, MODELS, MOD, KEYS = A.TAB, A.MODELS, A.MOD, A.KEYS
N_JOBS = A.N_JOBS
VARS = list(S.VARS)                                                    # s27's five variables
TEST_YEARS = A.TEST_YEARS
EXCLUDED = [2000, 2022, 2023, 2024, 2025, 2026]
YEARS = [y for y in range(2001, 2022) if y not in TEST_YEARS]           # 19 training years
NEAR_NONE = [2002, 2005, 2011]
MIN_N = A.MIN_N
CONFIGS = {"MB1": ("all", "R2"), "MB2": ("all", "R6"), "MB3": ("all", "R8"), "MB4": ("all", "T2"),
           "MB5": ("cg", "R8"), "MB6": ("rf", "R8")}
REFS = ["always none", "calendar", "VHI Kogan", "VHI tuned"]
check, guard = A.check, A.guard


# ---------------------------------------------------------------- inputs
def vhi_npz():
    z = np.load(MOD / "vhi2_subpixel.npz")
    return {"vci": z["vhi"], "years": z["years"], "months": z["months"], "mask_all": z["mask_all"]}


def vhi_cum(keys, npz=None):
    """Cumulative sub-pixel VHI_clip histogram per row (s35.vci_cum on s31c's VHI store)."""
    return A.vci_cum(keys, vhi_npz() if npz is None else npz)


def feature_rows(years, splits):
    c = A.colsets(VARS)
    cols = c["FC"] + c["FP5"] + c["FPP"]
    Al = pd.read_csv(MOD / "cmv_all.csv.gz")
    R = Al[Al.year.isin(years) & Al.split.isin(splits) & (Al.n_all >= MIN_N)][KEYS + ["split", "n_all"] + cols]
    R = R.sort_values(KEYS).reset_index(drop=True)
    out = {"all": R}
    for k in ("cg", "rf"):
        M = pd.read_csv(MOD / f"cmv_{k}.csv.gz", usecols=KEYS + cols)
        out[k] = R[KEYS + ["split", "n_all"]].merge(M, on=KEYS, how="left", validate="1:1")
        assert out[k][KEYS].equals(R[KEYS])
    return out


def training_frames(labels=None):
    lab = A.load_labels(YEARS) if labels is None else labels
    assert not lab.year.isin(TEST_YEARS + EXCLUDED).any(), "test-year or excluded-year labels in the frame"
    fr = feature_rows(YEARS, ["train"])
    out = {}
    for k, F in fr.items():
        G = F.merge(lab[KEYS + ["spei3", "cls", "split"]], on=KEYS, how="inner", suffixes=("", "_lab"), validate="1:1")
        assert (G.split == G.split_lab).all()
        out[k] = G.drop(columns="split_lab").reset_index(drop=True)
    for k in out:
        assert out[k][KEYS + ["cls"]].equals(out["all"][KEYS + ["cls"]])
        assert set(out[k].year) <= set(YEARS) and not out[k].year.isin(TEST_YEARS + EXCLUDED).any()
    return out


# ---------------------------------------------------------------- nested LOYO
def make_fa(frames):
    return {n: (lambda fy, pr, F=frames[m], k=kind: A.fit_apply(k, F, fy, pr, VARS)) for n, (m, kind) in CONFIGS.items()}


def references(y, others, cls, yr, month, C):
    r = A.references(y, others, cls, yr, month, C)                    # VCI names in s35 = vote on whatever C holds
    return {"always none": r["always none"], "calendar": r["calendar"], "VHI Kogan": r["VCI fixed"],
            "VHI tuned": r["VCI tuned"]}


def outer_fold(y, years, frames, C):
    t1 = time.time()
    F0 = frames["all"]
    cls, yr, month = F0.cls.values.astype(int), F0.year.values, F0.month.values
    others = [z for z in years if z != y]
    py = yr == y
    fa = make_fa(frames)
    inner, outer = {}, {}
    for name in CONFIGS:
        sc = [S.fast_f1(cls[yr == j], fa[name]([z for z in others if z != j], yr == j)) for j in others]
        inner[name] = float(np.mean(sc))
        outer[name] = metrics(cls[py], fa[name](others, py))
    ref = {k: metrics(cls[py], p) for k, p in references(y, others, cls, yr, month, C).items()}
    return {"year": y, "inner": inner, "outer": outer, "ref": ref, "seconds": time.time() - t1}


def verdict(nested, refs, years):
    nested, refs = nested.loc[years], refs.loc[years]
    means = refs[REFS].mean()
    best = max(REFS, key=lambda r: (means[r], -REFS.index(r)))
    win = nested > refs[best]
    w = [y for y in years if y not in NEAR_NONE]
    wins_w, wins_all = int(win.loc[w].sum()), int(win.sum())
    nm = float(nested.mean())
    return {"nested_mean": nm, "best_reference": best, "best_reference_mean": float(means[best]),
            "difference": nm - float(means[best]), "wins_win_folds": wins_w, "n_win_folds": len(w),
            "wins_all_folds": wins_all, "n_folds": len(years),
            "passed": bool(nm >= means[best] + 0.03 and wins_w >= 2 / 3 * len(w)),
            "reference_means": {k: float(v) for k, v in means.items()}}


def run_search(frames, C, years, out_dir, models_dir, n_jobs=N_JOBS, tag="", log=print):
    from joblib import Parallel, delayed
    out_dir, models_dir = Path(out_dir), Path(models_dir)
    guard(out_dir / "MB_search_summary.txt")
    for F in frames.values():
        assert not F.year.isin(TEST_YEARS + EXCLUDED).any(), "test or excluded years in the search frame"
    t0 = time.time()
    argv = list(sys.argv)
    sys.argv = [argv[0], "lib"]                                        # workers import s35 / s27
    try:
        gen = Parallel(n_jobs=n_jobs, return_as="generator")(delayed(outer_fold)(y, years, frames, C) for y in years)
        res = {r["year"]: r for r in A._logged(gen, log)}
    finally:
        sys.argv = argv
    I, O, N = [], [], []
    for y in years:
        r = res[y]
        best = max(r["inner"], key=r["inner"].get)
        for k in CONFIGS:
            I.append({"year": y, "config": k, "inner_macro_F1": r["inner"][k]})
            O.append({"year": y, "config": k, **r["outer"][k]})
        for k in REFS:
            O.append({"year": y, "config": f"ref: {k}", **r["ref"][k]})
        N.append({"year": y, "selected": best, "inner_macro_F1": r["inner"][best], "macro_F1": r["outer"][best]["macro_F1"],
                  "QWK": r["outer"][best]["QWK"], **{k: r["ref"][k]["macro_F1"] for k in REFS},
                  "near_all_none": y in NEAR_NONE})
    I, O, N = pd.DataFrame(I), pd.DataFrame(O), pd.DataFrame(N)
    v = verdict(N.set_index("year").macro_F1, N.set_index("year")[REFS], years)
    own = O[~O.config.str.startswith("ref")].groupby("config")[["macro_F1", "QWK"]].mean().reindex(list(CONFIGS))
    refm = O[O.config.str.startswith("ref")].groupby("config")[["macro_F1", "QWK"]].mean()
    freeze_cfg = max(CONFIGS, key=lambda k: (own.macro_F1[k], -list(CONFIGS).index(k)))
    I.to_csv(out_dir / "MB_search_inner.csv", index=False)
    O.to_csv(out_dir / "MB_search_outer.csv", index=False)
    N.to_csv(out_dir / "MB_search_nested.csv", index=False)
    F0 = frames["all"]
    L = [tag + "Track A round 2 (s36_modis_vhi_search.py run; docs/spec.md): nested leave-one-year-out selection over "
         f"{list(CONFIGS)} on MODIS full VHI inputs ({', '.join(VARS)}), stable-overpass years. EXPLORATORY (reuses "
         "Track A folds, so optimistic).",
         f"rows: {len(F0)} cell-months = training cells x {len(years)} training years ({years[0]}-{years[-1]}; 2004/2010 "
         f"and 2000/2022-2026 absent, asserted), n_all >= {MIN_N}", "",
         N.round(3).to_string(index=False), "",
         f"nested procedure: mean macro F1 {v['nested_mean']:.3f} (SD {N.macro_F1.std():.3f}), QWK {N.QWK.mean():.3f}",
         "reference means: " + ", ".join(f"{k} {x:.3f}" for k, x in v["reference_means"].items()),
         f"best reference: {v['best_reference']} {v['best_reference_mean']:.3f}; difference {v['difference']:+.3f}",
         f"wins (strictly better) vs {v['best_reference']}: {v['wins_win_folds']}/{v['n_win_folds']} folds that are not "
         f"near-all-none ({', '.join(map(str, NEAR_NONE))} excluded from this count only); {v['wins_all_folds']}/"
         f"{v['n_folds']} over all folds",
         f"declared pass rule (>= best reference + 0.03 and >= 2/3 of the {v['n_win_folds']} win folds): "
         f"{'PASSED' if v['passed'] else 'not met'}", "",
         "each configuration's own outer LOYO score (optimistic if the best is picked after the fact):",
         own.round(3).to_string(), "", "references (same rows and folds):", refm.round(3).to_string(), "",
         "selected per fold: " + str(N.selected.value_counts().to_dict()),
         f"configuration frozen if passed (best own {len(years)}-fold LOYO mean, first listed on a tie): {freeze_cfg}",
         f"run time {(time.time() - t0) / 60:.1f} min ({time.strftime('%Y-%m-%d %H:%M')}), n_jobs {n_jobs}",
         "Test years are NOT scored here."]
    txt = "\n".join(L) + "\n"
    (models_dir / "MB_decision.json").write_text(json.dumps(
        {**v, "selected_per_fold": dict(zip(map(int, N.year), N.selected)), "freeze_config": freeze_cfg,
         "own_macro_F1": own.macro_F1.round(6).to_dict(), "years": years, "selftest": bool(tag)}, indent=2))
    (out_dir / "MB_search_summary.txt").write_text(txt)
    log(txt)
    return I, O, N, v


# ---------------------------------------------------------------- freeze, test, thermal
def test_rows(mask):
    R = feature_rows(TEST_YEARS, ["train", "test"])[mask]
    R["set"] = np.where(R.split == "train", "temporal test", "strict test")
    return R


def freeze(out_dir=TAB, models_dir=MODELS, frames=None):
    out_dir, models_dir = Path(out_dir), Path(models_dir)
    if (out_dir / "MB_test_scores.csv").exists():
        sys.exit("MB_test_scores.csv exists: the test years were scored; the model may not be refitted")
    dec = json.loads((models_dir / "MB_decision.json").read_text())
    if not dec["passed"]:
        sys.exit("MB_decision.json: the declared pass rule was not met; nothing is frozen and 2004/2010 stay unscored")
    name = dec["freeze_config"]
    mask, kind = CONFIGS[name]
    frames = training_frames() if frames is None else frames
    D = frames[mask]
    assert not D.year.isin(TEST_YEARS + EXCLUDED).any()
    tr = np.ones(len(D), bool)
    oof = np.full(len(D), np.nan)
    for j in YEARS:
        pj = (D.year == j).values
        oof[pj] = A.model_pred(kind, D, tr & ~pj, pj, VARS)
    cuts = S.tune(oof, D.cls.values.astype(int))
    model = {"name": "ÇORAK Track A round 2 MODIS VHI model", "config": name, "mask": mask, "kind": kind, "vars": VARS,
             "parts": A.fit_parts(kind, D, tr, VARS), "cuts": cuts, "training_years": YEARS,
             "training_rows": int(len(D)), "label": "SPEI-3 class (labels_long_cell_month.csv), 0 severe .. 3 none",
             "decision": dec}
    assert np.allclose(A.predict_score(model, D), A.model_pred(kind, D, tr, tr, VARS), rtol=0, atol=1e-9)
    model["code_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                          cwd=A.ROOT).stdout.strip()
    model["frozen_at"] = time.strftime("%Y-%m-%d %H:%M %z")
    import joblib
    joblib.dump(model, models_dir / "MB_final.joblib")
    T = test_rows(mask)
    assert "cls" not in T.columns and "spei3" not in T.columns
    sc = A.predict_score(model, T)
    P = T[KEYS + ["set", "n_all"]].assign(score=sc, pred=np.digitize(sc, cuts))
    P.to_csv(out_dir / "MB_test_predictions.csv", index=False)
    js = {k: v for k, v in model.items() if k != "parts"}
    js["cuts"] = [float(x) for x in cuts]
    js["parts"] = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()} for p in model["parts"]]
    js["test_predictions"] = "outputs/tables/MB_test_predictions.csv (no labels; scored once by `test`)"
    (models_dir / "MB_final.json").write_text(json.dumps(js, indent=2, ensure_ascii=False))
    print(f"frozen {name} ({mask}, {kind}): cuts {np.round(cuts, 3)}; test-row predictions {len(P)} "
          f"{P.set.value_counts().to_dict()}")


def test(out_dir=TAB, models_dir=MODELS, test_labels=None, frames=None, C_train=None, C_test=None, tag=""):
    import joblib
    out_dir, models_dir = Path(out_dir), Path(models_dir)
    out = out_dir / "MB_test_scores.csv"
    guard(out, "the test years were already scored once")
    model = joblib.load(models_dir / "MB_final.joblib")
    P = pd.read_csv(out_dir / "MB_test_predictions.csv")
    lab = A.load_labels(TEST_YEARS) if test_labels is None else test_labels
    cm = P.merge(lab[KEYS + ["cls", "spei3", "split"]], on=KEYS, how="left", validate="1:1")
    assert cm.cls.notna().all() and len(cm) == len(P)
    cm["cls"] = cm.cls.astype(int)
    assert ((cm.split == "train") == (cm.set == "temporal test")).all()
    frames = training_frames() if frames is None else frames
    F0 = frames["all"]
    Ct = vhi_cum(F0[KEYS]) if C_train is None else C_train
    cuts_t = A.tune_vci(Ct, F0.cls.values.astype(int))
    Cs = vhi_cum(cm[KEYS]) if C_test is None else C_test
    tab = pd.concat([score_table(cm, f"MODIS {model['config']}"),
                     score_table(cm.assign(pred=A.vci_classes(Cs, (20, 30, 40))), "MODIS VHI Kogan 20/30/40"),
                     score_table(cm.assign(pred=A.vci_classes(Cs, cuts_t)),
                                 f"MODIS VHI tuned {tuple(int(x) for x in cuts_t)}")], ignore_index=True)
    for s_ in ("temporal test", "strict test"):
        assert tab[tab.set == s_].n_cell_months.nunique() == 1
    tab.to_csv(out, index=False)
    cols = ["method", "set", "n_cell_months", "macro_F1", "F1_lo", "F1_hi", "QWK", "QWK_lo", "QWK_hi", "accuracy",
            "recall_severe", "recall_moderate", "recall_mild", "recall_none"]
    L = [tag + f"Track A round 2 MODIS VHI model on 2004 + 2010, scored ONCE ({time.strftime('%Y-%m-%d %H:%M')}; frozen "
         f"{model['frozen_at']}, code {model['code_commit'][:7]}); temporal = training cells, strict = test cells; "
         f"VHI tuned cut-offs tuned on the {len(YEARS)} training years ({len(F0)} rows)", "",
         tab[cols].round(3).to_string(index=False)]
    for y in TEST_YEARS:
        for s_ in ("temporal test", "strict test"):
            d = cm[(cm.year == y) & (cm.set == s_)]
            L.append(f"{y} {s_}: n {len(d)}, model macro F1 {metrics(d.cls.values, d.pred.values)['macro_F1']:.3f}")
    txt = "\n".join(L) + "\n"
    (out_dir / "MB_test.txt").write_text(txt)
    print(txt)


def thermal(out_dir=TAB, frames=None, C_vhi=None, C_vci=None, tag=""):
    """Descriptive: on the same 19 years and rows, LOYO MODIS VHI tuned vs MODIS detrended VCI tuned (s35's)."""
    out_dir = Path(out_dir)
    if not (out_dir / "MB_search_summary.txt").exists():
        sys.exit("thermal joins labels outside the search: it runs only after `run` (MB_search_summary.txt)")
    guard(out_dir / "MB_thermal.txt")
    frames = training_frames() if frames is None else frames
    F0 = frames["all"]
    Ch = vhi_cum(F0[KEYS]) if C_vhi is None else C_vhi
    Cv = A.vci_cum(F0[KEYS]) if C_vci is None else C_vci
    cls, yr = F0.cls.values.astype(int), F0.year.values
    rows = []
    for y in YEARS:
        py, fit = yr == y, np.isin(yr, [z for z in YEARS if z != y])
        rows.append({"year": y, "n": int(py.sum()),
                     "VHI_tuned": metrics(cls[py], A.vci_classes(Ch[py], A.tune_vci(Ch[fit], cls[fit])))["macro_F1"],
                     "VCI_tuned": metrics(cls[py], A.vci_classes(Cv[py], A.tune_vci(Cv[fit], cls[fit])))["macro_F1"],
                     "VHI_Kogan": metrics(cls[py], A.vci_classes(Ch[py], (20, 30, 40)))["macro_F1"],
                     "VCI_fixed": metrics(cls[py], A.vci_classes(Cv[py], (20, 30, 40)))["macro_F1"],
                     "near_all_none": y in NEAR_NONE})
    R = pd.DataFrame(rows)
    d = R.VHI_tuned - R.VCI_tuned
    w = ~R.near_all_none
    L = [tag + "DESCRIPTIVE thermal test (docs/spec.md Track A round 2; no pass rule): leave-one-year-out on the same "
         f"{len(YEARS)} years and {len(F0)} rows; MODIS VHI (s31c) vs MODIS detrended VCI (s31b/s35), each tuned on "
         "the other 18 years (cut set 10..60 step 5, sub-pixel vote); Kogan / fixed 20/30/40 beside them.", "",
         R.round(3).to_string(index=False), "",
         f"means over {len(YEARS)} folds: VHI tuned {R.VHI_tuned.mean():.3f}, VCI tuned {R.VCI_tuned.mean():.3f} "
         f"(difference {d.mean():+.3f}, SE {d.std() / np.sqrt(len(d)):.3f}); VHI Kogan {R.VHI_Kogan.mean():.3f}, "
         f"VCI fixed {R.VCI_fixed.mean():.3f}",
         f"over the {int(w.sum())} folds that are not near-all-none: VHI tuned {R.VHI_tuned[w].mean():.3f}, VCI tuned "
         f"{R.VCI_tuned[w].mean():.3f}; VHI tuned better in {int((d[w] > 0).sum())}/{int(w.sum())} "
         f"({int((d > 0).sum())}/{len(d)} over all folds)",
         "Note: VCI histograms count the valid-VCI sub-pixels of each row (a superset of the valid-VHI sub-pixels)."]
    txt = "\n".join(L) + "\n"
    (out_dir / "MB_thermal.txt").write_text(txt)
    print(txt)


# ---------------------------------------------------------------- self-test (synthetic / shuffled labels only)
def selftest():
    t0 = time.time()
    rng = np.random.default_rng(1)
    # 1. pass rule over 19 folds, 16 win folds (11 wins needed)
    w = [y for y in YEARS if y not in NEAR_NONE]
    assert len(YEARS) == 19 and len(w) == 16
    refs = pd.DataFrame({r: 0.30 for r in REFS}, index=YEARS)
    refs["VHI tuned"] = 0.32
    for nwin, exp in ((11, True), (10, False)):
        nest = pd.Series(0.30, index=YEARS)
        nest.loc[w[:nwin]] = 0.45
        nest.loc[NEAR_NONE] = 0.45 if nwin == 10 else 0.30
        vv = verdict(nest, refs, YEARS)
        assert vv["passed"] == exp and vv["wins_win_folds"] == nwin and vv["best_reference"] == "VHI tuned", vv
    x_eq = (0.35 * 19 - 2 * 0.3199 - 3 * 0.35) / 14
    for eps, exp in ((-1e-6, False), (1e-6, True)):
        nest = pd.Series(x_eq + eps, index=YEARS)
        nest.loc[w[:2]] = 0.3199
        nest.loc[NEAR_NONE] = 0.35
        vv = verdict(nest, refs, YEARS)
        assert vv["passed"] == exp and vv["wins_win_folds"] == 14, (eps, vv)
    check(True, "pass rule: 11/16 strict wins pass, 10/16 fail (2002/2005/2011 wins never count); +0.03 margin binding")

    # 2. model code with s27's five variables equals s27 (on s27's frame, shuffled labels)
    T = S.TR.copy()
    perm = rng.permutation(len(T))
    T["cls"], T["spei3"] = T.cls.values[perm], T.spei3.values[perm]
    fit, pr = T.year.isin(S.YEARS[1:]).values, (T.year == S.YEARS[0]).values
    same = all(np.allclose(A.model_pred(k, T, fit, pr, VARS), S.model_pred(k, T, fit, pr), rtol=0, atol=1e-12)
               for k in ("R2", "R6", "R8", "T2"))
    check(same and np.array_equal(A.fit_apply("R8", T, S.YEARS[1:], pr, VARS), S.fit_apply("R8", T, S.YEARS[1:], pr)),
          "MB model forms with s27's five variables equal s27's R2/R6/R8/T2 and R8 fit_apply exactly")

    # 3. frames on real MODIS inputs with year-block shuffled labels
    lab = A.load_labels(YEARS)
    sh = A.year_block_shuffle(lab, YEARS)
    frames = training_frames(sh)
    F0 = frames["all"]
    colsF = A.colsets(VARS)
    fcols = colsF["FC"] + colsF["FP5"] + colsF["FPP"]
    check(set(F0.year) == set(YEARS) and all(F[KEYS].equals(F0[KEYS]) for F in frames.values())
          and all(c in F0.columns for c in fcols),
          f"frames: {len(F0)} rows (train cells x {len(YEARS)} years, n_all >= {MIN_N}), no 2004/2010 or 2000/2022-26, "
          f"masks share rows, {len(fcols)} input columns; labels year-block shuffled")
    refused = []
    for yb in (TEST_YEARS[0], 2022, 2000):
        bad = sh.iloc[:5].copy()
        bad["year"] = yb
        try:
            training_frames(pd.concat([sh, bad]))
            refused.append(False)
        except AssertionError:
            refused.append(True)
    check(all(refused), "a label table with a 2004, 2022 or 2000 row is refused by the frame builder")
    npz = vhi_npz()
    C = vhi_cum(F0[KEYS], npz)
    Cv = A.vci_cum(F0[KEYS])
    ok_h = np.array_equal(C[:, 101], F0.n_all.values) and (Cv[:, 101] >= F0.n_all.values).all()
    # direct sub-pixel vote for 30 random rows equals the histogram vote
    sp = pd.read_csv(A.CLIMATE_DIR / "cells_split.csv", usecols=["cell_id", "iy", "ix"]).set_index("cell_id")
    yl, ml = list(npz["years"]), list(npz["months"])
    for i in rng.choice(len(F0), 30, replace=False):
        r = F0.iloc[i]
        iy, ix = int(sp.loc[r.cell_id, "iy"]), int(sp.loc[r.cell_id, "ix"])
        blk = npz["vci"][yl.index(r.year), ml.index(r.month), iy * 20:(iy + 1) * 20, ix * 20:(ix + 1) * 20]
        mk = npz["mask_all"][iy * 20:(iy + 1) * 20, ix * 20:(ix + 1) * 20] & (blk != 255)
        v = blk[mk].astype(float)
        for cuts in ((20, 30, 40), (15, 35, 55)):
            p, _ = vote(np.zeros(len(v), int), 1, np.digitize(v, cuts))
            ok_h &= int(p[0]) == int(A.vci_classes(C[i:i + 1], cuts)[0])
    check(ok_h, "VHI histograms: counts equal n_all on every row; VCI counts >= n_all; histogram vote equals the direct "
                "s13.vote on the sub-pixels of 30 random rows (two cut sets)")
    yrs_all = set(np.load(MOD / "vhi2_subpixel.npz")["years"].tolist())
    z = np.load(MOD / "vhi2_subpixel.npz")["vhi"]
    check(all((z[sorted(yrs_all).index(y)] == 255).all() for y in EXCLUDED),
          "vhi2_subpixel.npz holds no VHI in 2000 or 2022-2026")

    # 4. the outer year never enters a fit and is never predicted in the inner loop; perturbation tests
    y0, sub_years = 2015, [2003, 2008, 2012, 2015, 2019, 2021]
    sub = {k: F[F.year.isin(sub_years)].reset_index(drop=True) for k, F in frames.items()}
    yr_s, cls_s = sub["all"].year.values, sub["all"].cls.values.astype(int)
    others = [z_ for z_ in sub_years if z_ != y0]
    fa = make_fa(sub)
    ok = True
    A.FIT_LOG = []
    for name in CONFIGS:
        A.FIT_LOG.clear()
        for j in others:
            fa[name]([z_ for z_ in others if z_ != j], yr_s == j)
        ok &= len(A.FIT_LOG) > 0 and all(y0 not in f and y0 not in p for f, p in A.FIT_LOG)
        A.FIT_LOG.clear()
        fa[name](others, yr_s == y0)
        ok &= all(y0 not in f for f, p in A.FIT_LOG)
    A.FIT_LOG = None
    m0 = yr_s == y0
    scr_l, scr_a = {}, {}
    rc, rs = rng.integers(0, 4, m0.sum()), rng.normal(size=m0.sum())
    for k, F in sub.items():
        G = F.copy()
        G.loc[m0, "cls"], G.loc[m0, "spei3"] = rc, rs
        scr_l[k] = G
        Hh = G.copy()
        for c in fcols:
            Hh.loc[m0, c] = rng.normal(size=m0.sum()) * 5
        scr_a[k] = Hh
    fl, fa2 = make_fa(scr_l), make_fa(scr_a)
    cls_a = scr_a["all"].cls.values.astype(int)
    ok &= all(np.mean([S.fast_f1(cls_s[yr_s == j], fa[n]([z_ for z_ in others if z_ != j], yr_s == j)) for j in others])
              == np.mean([S.fast_f1(cls_a[yr_s == j], fa2[n]([z_ for z_ in others if z_ != j], yr_s == j)) for j in others])
              for n in CONFIGS)
    ok &= all(np.array_equal(fa[n](others, m0), fl[n](others, m0)) for n in CONFIGS)
    Cs = C[F0.year.isin(sub_years).values]
    r1 = references(y0, others, cls_s, yr_s, sub["all"].month.values, Cs)
    r2 = references(y0, others, scr_l["all"].cls.values.astype(int), yr_s, sub["all"].month.values, Cs)
    ok &= all(np.array_equal(r1[k], r2[k]) for k in REFS)
    check(ok, f"outer year {y0}: in no fit (fit log), never predicted inside the inner loop; scrambling its labels and "
              "inputs leaves inner scores unchanged; scrambling its labels leaves its outer predictions and references "
              "unchanged")

    # 5. timings -> estimate
    tim = {}
    pr0 = (F0.year == YEARS[0]).values
    for name, (mask, kind) in CONFIGS.items():
        t1 = time.time()
        A.fit_apply(kind, frames[mask], YEARS[1:], pr0, VARS)
        tim[name] = time.time() - t1
    t1 = time.time()
    references(YEARS[0], YEARS[1:], F0.cls.values.astype(int), F0.year.values, F0.month.values, C)
    t_ref = time.time() - t1
    per_fold = sum(tim.values()) * (len(YEARS) - 1) * (len(YEARS) - 2) / (len(YEARS) - 1) + sum(tim.values()) + t_ref
    print("timing: one fit_apply on 18 fit years: " + ", ".join(f"{k} {v:.1f} s" for k, v in tim.items())
          + f"; references {t_ref:.1f} s; one outer fold ~{per_fold / 60:.1f} min sequential", flush=True)

    # 6. run path on shuffled labels (8 folds, temp), sequential = parallel, guards, freeze / test / thermal
    tmp = Path(tempfile.mkdtemp(prefix="s36_selftest_"))
    yrs8 = [2001, 2003, 2007, 2008, 2013, 2016, 2017, 2021]
    s8 = {k: F[F.year.isin(yrs8)].reset_index(drop=True) for k, F in frames.items()}
    C8 = C[F0.year.isin(yrs8).values]
    tag = "SELFTEST ON SHUFFLED LABELS (not a result)\n"
    t1 = time.time()
    I, O, N, v = run_search(s8, C8, yrs8, tmp, tmp, tag=tag, log=lambda *_: None)
    t8 = time.time() - t1
    y2 = yrs8[2]
    rs_ = outer_fold(y2, yrs8, s8, C8)
    Iy, Oy = I[I.year == y2].set_index("config"), O[O.year == y2].set_index("config")
    same = all(rs_["inner"][k] == Iy.inner_macro_F1[k] and rs_["outer"][k]["macro_F1"] == Oy.macro_F1[k] for k in CONFIGS)
    same &= all(rs_["ref"][k]["macro_F1"] == Oy.macro_F1[f"ref: {k}"] for k in REFS)
    txt = (tmp / "MB_search_summary.txt").read_text()
    check(same and len(I) == 8 * 6 and len(O) == 8 * 10 and txt.startswith("SELFTEST") and (tmp / "MB_decision.json").exists(),
          f"run path (8 folds, 4 workers, {t8:.0f} s) wrote MB tables, summary, decision to {tmp}; fold {y2} "
          "recomputed in this process equals the worker's")
    own = lambda O_: str(O_[~O_.config.str.startswith("ref")].groupby("config").macro_F1.mean().round(3).to_dict())
    check(v["difference"] < 0.03 and not v["passed"],
          f"year-block shuffled labels: no gain (nested {N.macro_F1.mean():.3f}, best reference {v['best_reference']} "
          f"{v['best_reference_mean']:.3f}, difference {v['difference']:+.3f}); own {own(O)}")
    tmp_r = Path(tempfile.mkdtemp(prefix="s36_selftest_row_"))
    perm = rng.permutation(len(s8["all"]))
    r8 = {k: F.assign(cls=F.cls.values[perm], spei3=F.spei3.values[perm]) for k, F in s8.items()}
    _, Or, Nr, vr = run_search(r8, C8, yrs8, tmp_r, tmp_r, tag=tag, log=lambda *_: None)
    check(abs(vr["difference"]) < 0.05 and not vr["passed"],
          f"row-shuffled labels: nested {Nr.macro_F1.mean():.3f} near the best reference {vr['best_reference']} "
          f"{vr['best_reference_mean']:.3f} (difference {vr['difference']:+.3f}); own {own(Or)}")
    try:
        run_search(s8, C8, yrs8, tmp, tmp)
        r_run = False
    except SystemExit:
        r_run = True
    dec = json.loads((tmp / "MB_decision.json").read_text())
    dec["passed"] = False
    (tmp / "MB_decision.json").write_text(json.dumps(dec))
    try:
        freeze(tmp, tmp, frames)
        r_np = False
    except SystemExit:
        r_np = True
    check(r_run and r_np and not (tmp / "MB_final.joblib").exists(),
          "run refuses to rerun; freeze refuses when MB_decision.json says not passed")
    for cfg in ("MB3", "MB4", "MB6"):
        dec.update(passed=True, freeze_config=cfg)
        (tmp / "MB_decision.json").write_text(json.dumps(dec))
        freeze(tmp, tmp, frames)
    P = pd.read_csv(tmp / "MB_test_predictions.csv")
    check(set(P.year) == set(TEST_YEARS) and "cls" not in P.columns and "spei3" not in P.columns
          and set(P.set) == {"temporal test", "strict test"},
          f"freeze (forced 'passed' in temp; MB3, MB4, MB6): parts reproduce model_pred; {len(P)} test-row predictions "
          "without labels")
    syn = P[KEYS].copy()                                               # SYNTHETIC test labels, never the real ones
    syn["spei3"] = rng.normal(-0.5, 1.0, len(syn))
    syn["cls"] = np.digitize(syn.spei3, SPEI_CUTS)
    syn["split"] = np.where(P.set == "temporal test", "train", "test")
    Ct = vhi_cum(P[KEYS], npz)
    tag_t = "SELFTEST ON SYNTHETIC TEST LABELS AND SHUFFLED TRAINING LABELS (not a result)\n"
    test(tmp, tmp, syn, frames, C, Ct, tag=tag_t)
    sc = pd.read_csv(tmp / "MB_test_scores.csv")
    ok_t = len(sc) == 6 and sc.groupby("set").n_cell_months.nunique().eq(1).all()
    try:
        test(tmp, tmp, syn, frames, C, Ct)
        r1_ = False
    except SystemExit:
        r1_ = True
    try:
        freeze(tmp, tmp, frames)
        r2_ = False
    except SystemExit:
        r2_ = True
    check(ok_t and r1_ and r2_, "test (synthetic test labels, temp): model, VHI Kogan, VHI tuned on the same cell-months; "
                                "test refuses to rerun; freeze refuses once MB_test_scores.csv exists")
    tmp2 = Path(tempfile.mkdtemp(prefix="s36_selftest_thermal_"))
    try:
        thermal(tmp2, frames, C, Cv)
        r3 = False
    except SystemExit:
        r3 = True
    (tmp2 / "MB_search_summary.txt").write_text("selftest\n")
    thermal(tmp2, frames, C, Cv, tag=tag)
    try:
        thermal(tmp2, frames, C, Cv)
        r4 = False
    except SystemExit:
        r4 = True
    check(r3 and r4 and (tmp2 / "MB_thermal.txt").exists(),
          "thermal refuses before `run`, runs once (shuffled labels, temp), refuses to rerun")
    print(f"run estimate: {len(YEARS)} outer folds x ~{per_fold / 60:.1f} min / {N_JOBS} workers ~ "
          f"{len(YEARS) * per_fold / N_JOBS / 60:.0f} min (+ worker start-up); the 8-fold selftest run took {t8:.0f} s; "
          f"selftest total {(time.time() - t0) / 60:.1f} min", flush=True)
    print("selftest: all checks PASSED")


def run():
    guard(TAB / "MB_search_summary.txt")
    t0 = time.time()
    frames = training_frames()
    for F in frames.values():
        assert not F.year.isin(TEST_YEARS + EXCLUDED).any() and set(F.year) == set(YEARS)
    C = vhi_cum(frames["all"][KEYS])
    assert np.array_equal(C[:, 101], frames["all"].n_all.values)
    print(f"frames and histograms ready ({time.time() - t0:.0f} s); {len(frames['all'])} rows", flush=True)
    run_search(frames, C, YEARS, TAB, MODELS)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "selftest":
        selftest()
    elif mode == "run":
        run()
    elif mode == "freeze":
        freeze()
    elif mode == "test":
        test()
    elif mode == "thermal":
        thermal()
    else:
        sys.exit("usage: python s36_modis_vhi_search.py selftest | run | freeze | test | thermal")
