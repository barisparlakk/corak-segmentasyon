"""Phase 3, Track A4: declared search on MODIS detrended NDVI-only inputs, 24 training years 2001-2026 (fresh test).

Declared in docs/spec.md, "Track A" (A1, A4) as amended by "Track A data result and amendment" (NDVI only, detrended;
VCI references). Inputs: s31b's data/modis/cmn_{all,cg,rf}.csv.gz and vci_subpixel.npz (label-free); labels:
data/climate/labels_long_cell_month.csv.

Rows: training cells x the 24 training years (2001-2026 minus 2004, 2010), cell-months with n_all >= 20 valid 'all'
  sub-pixels (the scored unit, also the fitting rows); buffer and test cells never; 2004/2010 are never in the frame
  of `run` (asserted). All configurations and references are scored on exactly these rows.
Configurations (VARS = [VCI, NDVI_z]; MODIS analogues of s27's R2, R6, R8, T2; ridge alpha 10):
  MA1  province ridge, p_ lags 0-2 + pp_                 (R2)
  MA2  cell ridge, c_ + p_ lags 0-2                      (R6)
  MA3  0.5 MA1 + 0.5 MA2                                 (R8)
  MA4  province ridge, p_ lags 0-5 + pp_                 (T2)
  MA5  MA3 on means from the cg mask                     (cell and province means)
  MA6  MA3 on means from the rf mask
  Built with s27.prov_ridge / s27.design (own column lists; s27 not edited); 3 cut-offs by s27.tune on inner
  leave-one-year-out predictions of the fit years (as s27.fit_apply).
References per outer fold, same rows, fitted on the 23 other years: always none; calendar (majority class per calendar
  month in the fit years); VCI fixed (Kogan 20/30/40 on sub-pixel VCI, cell class by s13.vote); VCI tuned (one cut set
  from 10..60 step 5, the s15.tune_cuts loop with s13 macro F1 on the fit years, sub-pixel vote).
Nested LOYO: for each of the 24 outer years, every configuration's inner score is the mean macro F1 (s27.fast_f1) of
  LOYO over the other 23 years; the highest inner score is selected (first listed on an exact tie) and its outer score
  (s13.metrics) is the nested score. Pass rule: nested mean >= best reference's mean (highest 24-fold mean) + 0.03 AND
  strictly better than that reference in >= 2/3 of the 20 folds that are not near-all-none (2002, 2005, 2011, 2026
  are excluded from the win count only); the 24-fold win count is reported beside it.

  python s35_modis_search.py selftest   synthetic / shuffled-label checks only (no real score), timings, run estimate
  python s35_modis_search.py run        the declared search -> outputs/tables/MA_search_{inner,outer,nested}.csv,
                                        MA_search_summary.txt, outputs/models/MA_decision.json (refuses to rerun)
  python s35_modis_search.py freeze     only if MA_decision.json says passed: fit on all 24 years -> outputs/models/
                                        MA_final.{joblib,json}, test-row predictions WITHOUT labels -> outputs/tables/
                                        MA_test_predictions.csv (refuses once MA_test_scores.csv exists)
  python s35_modis_search.py test       score 2004 + 2010 ONCE (temporal = train cells, strict = test cells) beside VCI
                                        fixed and VCI tuned (tuned on all 24 training years) -> MA_test_scores.csv,
                                        MA_test.txt (refuses to rerun)
Interpretations (fixed with the code): the scored unit is also the fitting unit (as s27's rows); the cg / rf frames
  keep the 'all' rows and their NaN inputs are filled with the fit mean by s27.design (as s33); the vote is s13.vote
  (tie -> the tied class closest to the mean class, then the drier); calendar ties as s27.check_references
  (value_counts().idxmax()); the configuration frozen after a pass is the one with the best own 24-fold LOYO mean
  (first listed on a tie); the label file is read whole and every year outside the 24 is dropped at once.

  python s35_modis_search.py bridge-cv  descriptive, after `run`: MODIS VCI tuned LOYO on the 11 Landsat training years
                                        beside A_v2's VHI tuned -> MA_bridge_cv.txt (refuses to rerun)
"""
import os

N_JOBS = 4                                                 # n_jobs <= 4 (Phase 3 rule); one BLAS thread per worker
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import itertools  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_ARGV = list(sys.argv)
sys.argv = [sys.argv[0], "lib"]                            # s27 builds its inputs and runs no search
import s27_search as S  # noqa: E402
sys.argv = _ARGV
from config import CLIMATE_DIR, DATA, ROOT, SPEI_CUTS  # noqa: E402
from s13_eval import CLASSES, metrics, score_table, vote  # noqa: E402

TAB, MODELS = ROOT / "outputs" / "tables", ROOT / "outputs" / "models"
MOD = DATA / "modis"
VARS = ["VCI", "NDVI_z"]
TEST_YEARS = json.loads((CLIMATE_DIR / "test_years_long.json").read_text())["test_years"]
YEARS = [y for y in range(2001, 2027) if y not in TEST_YEARS]          # the 24 training years
NEAR_NONE = [2002, 2005, 2011, 2026]                                    # spec A1: out of the win count only
MIN_N = 20
CONFIGS = {"MA1": ("all", "R2"), "MA2": ("all", "R6"), "MA3": ("all", "R8"), "MA4": ("all", "T2"),
           "MA5": ("cg", "R8"), "MA6": ("rf", "R8")}                   # listing order = tie order
REFS = ["always none", "calendar", "VCI fixed", "VCI tuned"]
VCI_COMBOS = list(itertools.combinations(np.arange(10, 65, 5), 3))      # s15.tune_cuts grid and order
KEYS = ["cell_id", "year", "month"]
OK, FAIL = "PASS", "FAIL"
FIT_LOG = None                                             # selftest: list of (fit years, predicted years)


def check(cond, msg):
    print(f"{OK if cond else FAIL}: {msg}", flush=True)
    if not cond:
        sys.exit(1)


def guard(path, what="this declared run was already done once"):
    if Path(path).exists():
        sys.exit(f"{Path(path).name} exists: {what}; nothing is run again")


# ---------------------------------------------------------------- models (s27 building blocks, own column lists)
def colsets(vars_):
    return {"FC": [f"c_{v}_{l}" for v in vars_ for l in (0, 1, 2)],
            "FP": [f"p_{v}_{l}" for v in vars_ for l in (0, 1, 2)],
            "FP5": [f"p_{v}_{l}" for v in vars_ for l in range(6)],
            "FPP": [f"pp_{v}" for v in vars_]}


def model_pred(kind, D, fit, pred, vars_=VARS):
    """Predicted SPEI-3 for rows `pred` of D, fitted on rows `fit` (bool arrays). kind: R2, R6, R8, T2 (s27 forms)."""
    from sklearn.linear_model import Ridge
    if FIT_LOG is not None and kind != "R8":
        FIT_LOG.append((set(np.unique(D.year.values[fit]).tolist()), set(np.unique(D.year.values[pred]).tolist())))
    c = colsets(vars_)
    if kind == "R2":
        return S.prov_ridge(D, c["FP"] + c["FPP"], 10.0, fit, pred)
    if kind == "T2":
        return S.prov_ridge(D, c["FP5"] + c["FPP"], 10.0, fit, pred)
    if kind == "R6":
        A = S.design(D, c["FC"] + c["FP"], fit, True)
        return Ridge(alpha=10.0).fit(A[fit], D.spei3[fit]).predict(A[pred])
    if kind == "R8":
        return 0.5 * model_pred("R2", D, fit, pred, vars_) + 0.5 * model_pred("R6", D, fit, pred, vars_)
    raise ValueError(kind)


def fit_apply(kind, D, fit_years, pred_rows, vars_=VARS):
    """s27.fit_apply for a ridge configuration: cut-offs tuned on out-of-fold predictions within fit_years."""
    fit = D.year.isin(fit_years).values
    oof = np.full(len(D), np.nan)
    for j in fit_years:
        oof[(D.year == j).values] = model_pred(kind, D, fit & (D.year != j).values, (D.year == j).values, vars_)
    cuts = S.tune(oof[fit], D.cls.values[fit])
    return S.classify(model_pred(kind, D, fit, pred_rows, vars_), cuts)


# ---------------------------------------------------------------- sub-pixel VCI references
def vote_counts(c):
    """s13.vote on a (groups x 4) class-count matrix (same arithmetic: closest to the mean class, then drier)."""
    c = c.astype(float)
    n = c.sum(1)
    mean_cls = (c * np.array(CLASSES)).sum(1) / np.maximum(n, 1)
    top = c == c.max(axis=1, keepdims=True)
    dist = np.abs(np.array(CLASSES)[None, :] - mean_cls[:, None])
    return np.argmax(np.where(top, -dist, -np.inf), axis=1)


def vci_cum(keys, npz=None):
    """Per row of keys (cell_id, year, month): cumulative histogram C (rows x 102) of the floored sub-pixel VCI of the
    valid 'all' sub-pixels of the cell, C[:, v] = number of sub-pixels with VCI < v (C[:, 101] = all valid)."""
    z = np.load(MOD / "vci_subpixel.npz") if npz is None else npz
    vci, yrs, mos, mall = z["vci"], list(z["years"]), list(z["months"]), z["mask_all"]
    sp = pd.read_csv(CLIMATE_DIR / "cells_split.csv", usecols=["cell_id", "iy", "ix"]).set_index("cell_id")
    Hh, Ww = mall.shape
    NX = Ww // 20
    cidx = ((np.arange(Hh) // 20)[:, None] * NX + (np.arange(Ww) // 20)[None, :])
    ncell = (Hh // 20) * NX
    out = np.zeros((len(keys), 102), np.int32)
    cflat = (sp.iy * NX + sp.ix).reindex(keys.cell_id.values).values
    assert np.isfinite(cflat).all()
    for (y, m), g in keys.groupby(["year", "month"]).groups.items():
        a = vci[yrs.index(y), mos.index(m)]
        ok = mall & (a != 255)
        h = np.bincount(cidx[ok] * 101 + a[ok].astype(np.int64), minlength=ncell * 101).reshape(ncell, 101)
        pos = keys.index.get_indexer(g)
        out[pos, 1:] = np.cumsum(h[cflat[pos].astype(int)], axis=1)
    return out


def vci_classes(C, cuts):
    c1, c2, c3 = (int(x) for x in cuts)
    k = np.stack([C[:, c1], C[:, c2] - C[:, c1], C[:, c3] - C[:, c2], C[:, 101] - C[:, c3]], 1)
    return vote_counts(k)


def tune_vci(C, y):
    """s15.tune_cuts: the first cut set (itertools order) with the strictly highest s13 macro F1."""
    best = (-1, (20, 30, 40))
    for cuts in VCI_COMBOS:
        f1 = metrics(y, vci_classes(C, cuts))["macro_F1"]
        if f1 > best[0]:
            best = (f1, cuts)
    return best[1]


def references(y, others, cls, yr, month, C):
    """Reference classes for the rows of year y, fitted on the years `others`."""
    py, fit = yr == y, np.isin(yr, others)
    cal = pd.Series(cls[fit]).groupby(month[fit]).agg(lambda q: q.value_counts().idxmax())
    return {"always none": np.full(py.sum(), 3), "calendar": pd.Series(month[py]).map(cal).values.astype(int),
            "VCI fixed": vci_classes(C[py], (20, 30, 40)), "VCI tuned": vci_classes(C[py], tune_vci(C[fit], cls[fit]))}


# ---------------------------------------------------------------- frames
def load_labels(years):
    lab = pd.read_csv(CLIMATE_DIR / "labels_long_cell_month.csv", usecols=KEYS + ["spei3", "cls", "split"])
    lab = lab[lab.year.isin(years)].reset_index(drop=True)              # other years dropped at once
    assert (lab.cls.values == np.digitize(lab.spei3.values, SPEI_CUTS)).all()
    return lab


def feature_rows(years, splits):
    """Label-free rows: cmn_all keys with n_all >= 20 for `years` and cell `splits`, and the three mask frames'
    columns (same rows, same order)."""
    c = colsets(VARS)
    cols = c["FC"] + c["FP5"] + c["FPP"]
    A = pd.read_csv(MOD / "cmn_all.csv.gz")
    R = A[A.year.isin(years) & A.split.isin(splits) & (A.n_all >= MIN_N)][KEYS + ["split", "n_all"] + cols]
    R = R.sort_values(KEYS).reset_index(drop=True)
    out = {"all": R}
    for k in ("cg", "rf"):
        M = pd.read_csv(MOD / f"cmn_{k}.csv.gz", usecols=KEYS + cols)
        out[k] = R[KEYS + ["split", "n_all"]].merge(M, on=KEYS, how="left", validate="1:1")
        assert out[k][KEYS].equals(R[KEYS])
    return out


def year_block_shuffle(lab, years, shift=7):
    """Selftest null: each year's labels are moved to another training year (cyclic shift), keyed by cell and month;
    a (cell, month) missing in the source year (2026 has no October) drops the row."""
    m = dict(zip(years, years[shift:] + years[:shift]))
    L = lab.copy()
    L["year"] = L.year.map({v: k for k, v in m.items()})              # labels of m[y] land on y
    return L


def training_frames(labels=None):
    """Training cells x 24 training years with n_all >= 20, labels joined. labels: a label table to use instead of the
    real one (selftest: shuffled). Test years are asserted absent."""
    lab = load_labels(YEARS) if labels is None else labels
    assert not lab.year.isin(TEST_YEARS).any(), "test-year labels in the frame"
    fr = feature_rows(YEARS, ["train"])
    out = {}
    for k, F in fr.items():
        G = F.merge(lab[KEYS + ["spei3", "cls", "split"]], on=KEYS, how="inner", suffixes=("", "_lab"), validate="1:1")
        assert (G.split == G.split_lab).all()
        out[k] = G.drop(columns="split_lab").reset_index(drop=True)
    for k in out:
        assert out[k][KEYS + ["cls"]].equals(out["all"][KEYS + ["cls"]])
        assert not out[k].year.isin(TEST_YEARS).any() and set(out[k].year) <= set(YEARS)
    return out


# ---------------------------------------------------------------- nested LOYO
def make_fa(frames, vars_=VARS):
    return {n: (lambda fy, pr, F=frames[m], k=kind: fit_apply(k, F, fy, pr, vars_)) for n, (m, kind) in CONFIGS.items()}


def outer_fold(y, years, frames, C):
    """One outer year: inner scores of every configuration (the outer year in no fit and no prediction), outer
    scores of every configuration, and the references."""
    t1 = time.time()
    F0 = frames["all"]
    cls, yr, month = F0.cls.values.astype(int), F0.year.values, F0.month.values
    others = [z for z in years if z != y]
    py = yr == y
    fa = make_fa(frames)
    inner, outer = {}, {}
    for name in CONFIGS:
        sc = []
        for j in others:
            pj = yr == j
            sc.append(S.fast_f1(cls[pj], fa[name]([z for z in others if z != j], pj)))
        inner[name] = float(np.mean(sc))
        outer[name] = metrics(cls[py], fa[name](others, py))
    ref = {k: metrics(cls[py], p) for k, p in references(y, others, cls, yr, month, C).items()}
    return {"year": y, "inner": inner, "outer": outer, "ref": ref, "seconds": time.time() - t1}


def verdict(nested, refs, years):
    """nested: per-fold macro F1 (Series by year); refs: DataFrame year x REFS. Best reference = highest 24-fold mean
    (first listed on a tie); wins strict, over the folds not in NEAR_NONE."""
    nested, refs = nested.loc[years], refs.loc[years]
    means = refs[REFS].mean()
    best = max(REFS, key=lambda r: (means[r], -REFS.index(r)))
    win = nested > refs[best]
    w20 = [y for y in years if y not in NEAR_NONE]
    wins20, wins_all = int(win.loc[w20].sum()), int(win.sum())
    nm = float(nested.mean())
    passed = bool(nm >= means[best] + 0.03 and wins20 >= 2 / 3 * len(w20))
    return {"nested_mean": nm, "best_reference": best, "best_reference_mean": float(means[best]),
            "difference": nm - float(means[best]), "wins_win_folds": wins20, "n_win_folds": len(w20),
            "wins_all_folds": wins_all, "n_folds": len(years), "passed": passed,
            "reference_means": {k: float(v) for k, v in means.items()}}


def _logged(gen, log):
    for r in gen:
        best = max(r["inner"], key=r["inner"].get)
        log(f"  outer {r['year']}: inner " + ", ".join(f"{k} {v:.3f}" for k, v in r["inner"].items())
            + f" -> {best} {r['outer'][best]['macro_F1']:.3f}; refs " + ", ".join(
                f"{k} {v['macro_F1']:.3f}" for k, v in r["ref"].items()) + f"  ({r['seconds']:.0f} s)")
        yield r


def run_search(frames, C, years, out_dir, models_dir, n_jobs=N_JOBS, tag="", log=print):
    from joblib import Parallel, delayed
    out_dir, models_dir = Path(out_dir), Path(models_dir)
    guard(out_dir / "MA_search_summary.txt")
    for F in frames.values():
        assert not F.year.isin(TEST_YEARS).any(), "test years in the search frame"
    t0 = time.time()
    res = {}
    argv = list(sys.argv)
    sys.argv = [argv[0], "lib"]                            # spawned workers import s27, which reads sys.argv[1]
    try:
        gen = Parallel(n_jobs=n_jobs, return_as="generator")(delayed(outer_fold)(y, years, frames, C) for y in years)
        results = list(_logged(gen, log))
    finally:
        sys.argv = argv
    for r in results:
        res[r["year"]] = r
    I, O, N = [], [], []
    for y in years:
        r = res[y]
        best = max(r["inner"], key=r["inner"].get)        # first listed on an exact tie (dict order)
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
    I.to_csv(out_dir / "MA_search_inner.csv", index=False)
    O.to_csv(out_dir / "MA_search_outer.csv", index=False)
    N.to_csv(out_dir / "MA_search_nested.csv", index=False)
    F0 = frames["all"]
    L = [tag + "Track A4 (s35_modis_search.py run; docs/spec.md Phase 3, Track A as amended): nested leave-one-year-out "
         f"selection over {list(CONFIGS)} on MODIS detrended NDVI-only inputs (VCI, NDVI_z)",
         f"rows: {len(F0)} cell-months = training cells x {len(years)} training years ({years[0]}-{years[-1]}, test years "
         f"{TEST_YEARS} absent, asserted), n_all >= {MIN_N}; per-year rows {F0.groupby('year').size().min()}-"
         f"{F0.groupby('year').size().max()}", "",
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
         f"configuration frozen if passed (best own 24-fold LOYO mean, first listed on a tie): {freeze_cfg}",
         f"run time {(time.time() - t0) / 60:.1f} min ({time.strftime('%Y-%m-%d %H:%M')}), n_jobs {n_jobs}",
         "Test years are NOT scored here."]
    txt = "\n".join(L) + "\n"
    (models_dir / "MA_decision.json").write_text(json.dumps(
        {**v, "selected_per_fold": dict(zip(map(int, N.year), N.selected)), "freeze_config": freeze_cfg,
         "own_macro_F1": own.macro_F1.round(6).to_dict(), "years": years, "selftest": bool(tag)}, indent=2))
    (out_dir / "MA_search_summary.txt").write_text(txt)
    log(txt)
    return I, O, N, v


# ---------------------------------------------------------------- freeze and test
def fit_parts(kind, D, fit, vars_=VARS):
    """Explicit ridge parts (as s28.fit_parts) that reproduce model_pred(kind, D, fit, .) exactly."""
    from sklearn.linear_model import Ridge
    c = colsets(vars_)
    if kind == "R8":
        return [dict(p, weight=0.5) for sub in ("R2", "R6") for p in fit_parts(sub, D, fit, vars_)]
    if kind in ("R2", "T2"):
        cols = (c["FP"] if kind == "R2" else c["FP5"]) + c["FPP"]
        P = D.groupby(["year", "month"]).agg(**{q: (q, "first") for q in cols})
        tgt = D.loc[fit].groupby(["year", "month"]).spei3.mean()
        A, y, level = P.loc[tgt.index, cols].to_numpy(float), tgt.values, "province-month"
    else:
        cols = c["FC"] + c["FP"]
        A, y, level = D.loc[fit, cols].to_numpy(float), D.spei3[fit].values, "cell-month"
    mu = np.nanmean(A, 0)
    A = np.where(np.isnan(A), mu, A)
    sd = A.std(0)
    sd = np.where(sd > 0, sd, 1)
    m = Ridge(alpha=10.0).fit((A - mu) / sd, y)
    return [{"part": kind, "level": level, "weight": 1.0, "alpha": 10.0, "features": list(cols), "mean": mu,
             "sd": sd, "coef": m.coef_, "intercept": float(m.intercept_)}]


def predict_score(model, D):
    s = np.zeros(len(D))
    for p in model["parts"]:
        A = D[p["features"]].to_numpy(float)
        A = np.where(np.isnan(A), p["mean"], A)
        s += p["weight"] * (((A - p["mean"]) / p["sd"]) @ p["coef"] + p["intercept"])
    return s


def test_rows(mask):
    """Label-free test rows: non-buffer cells x 2004/2010, n_all >= 20; set from the cell split."""
    R = feature_rows(TEST_YEARS, ["train", "test"])[mask]
    R["set"] = np.where(R.split == "train", "temporal test", "strict test")
    return R


def freeze(out_dir=TAB, models_dir=MODELS, frames=None):
    out_dir, models_dir = Path(out_dir), Path(models_dir)
    if (out_dir / "MA_test_scores.csv").exists():
        sys.exit("MA_test_scores.csv exists: the test years were scored; the model may not be refitted")
    dec = json.loads((models_dir / "MA_decision.json").read_text())
    if not dec["passed"]:
        sys.exit("MA_decision.json: the declared pass rule was not met; nothing is frozen and 2004/2010 stay unscored")
    name = dec["freeze_config"]
    mask, kind = CONFIGS[name]
    frames = training_frames() if frames is None else frames
    D = frames[mask]
    assert not D.year.isin(TEST_YEARS).any()
    tr = np.ones(len(D), bool)
    oof = np.full(len(D), np.nan)
    for j in YEARS:
        pj = (D.year == j).values
        oof[pj] = model_pred(kind, D, tr & ~pj, pj)
    cuts = S.tune(oof, D.cls.values.astype(int))
    model = {"name": "ÇORAK Track A MODIS model", "config": name, "mask": mask, "kind": kind, "vars": VARS,
             "parts": fit_parts(kind, D, tr), "cuts": cuts, "training_years": YEARS, "training_rows": int(len(D)),
             "label": "SPEI-3 class (labels_long_cell_month.csv), 0 severe .. 3 none", "decision": dec}
    assert np.allclose(predict_score(model, D), model_pred(kind, D, tr, tr), rtol=0, atol=1e-9), "parts != model_pred"
    model["code_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                          cwd=ROOT).stdout.strip()
    model["frozen_at"] = time.strftime("%Y-%m-%d %H:%M %z")
    import joblib
    joblib.dump(model, models_dir / "MA_final.joblib")
    T = test_rows(mask)
    assert "cls" not in T.columns and "spei3" not in T.columns
    sc = predict_score(model, T)
    P = T[KEYS + ["set", "n_all"]].assign(score=sc, pred=np.digitize(sc, cuts))
    P.to_csv(out_dir / "MA_test_predictions.csv", index=False)
    js = {k: v for k, v in model.items() if k != "parts"}
    js["cuts"] = [float(x) for x in cuts]
    js["parts"] = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()} for p in model["parts"]]
    js["test_predictions"] = "outputs/tables/MA_test_predictions.csv (no labels; scored once by `test`)"
    (models_dir / "MA_final.json").write_text(json.dumps(js, indent=2, ensure_ascii=False))
    print(f"frozen {name} ({mask}, {kind}): cuts {np.round(cuts, 3)}; test-row predictions {len(P)} "
          f"{P.set.value_counts().to_dict()}")


def test(out_dir=TAB, models_dir=MODELS, test_labels=None, frames=None, C_train=None, C_test=None, tag=""):
    import joblib
    out_dir, models_dir = Path(out_dir), Path(models_dir)
    out = out_dir / "MA_test_scores.csv"
    guard(out, "the test years were already scored once")
    model = joblib.load(models_dir / "MA_final.joblib")
    P = pd.read_csv(out_dir / "MA_test_predictions.csv")
    lab = load_labels(TEST_YEARS) if test_labels is None else test_labels
    cm = P.merge(lab[KEYS + ["cls", "spei3", "split"]], on=KEYS, how="left", validate="1:1")
    assert cm.cls.notna().all() and len(cm) == len(P)
    cm["cls"] = cm.cls.astype(int)
    assert ((cm.split == "train") == (cm.set == "temporal test")).all()
    frames = training_frames() if frames is None else frames
    F0 = frames["all"]
    Ct = vci_cum(F0[KEYS]) if C_train is None else C_train
    cuts_t = tune_vci(Ct, F0.cls.values.astype(int))
    Cs = vci_cum(cm[KEYS]) if C_test is None else C_test
    tabs = [score_table(cm, f"MODIS {model['config']}"),
            score_table(cm.assign(pred=vci_classes(Cs, (20, 30, 40))), "VCI fixed 20/30/40"),
            score_table(cm.assign(pred=vci_classes(Cs, cuts_t)), f"VCI tuned {tuple(int(x) for x in cuts_t)}")]
    tab = pd.concat(tabs, ignore_index=True)
    for s_ in ("temporal test", "strict test"):
        assert tab[tab.set == s_].n_cell_months.nunique() == 1
    tab.to_csv(out, index=False)
    cols = ["method", "set", "n_cell_months", "macro_F1", "F1_lo", "F1_hi", "QWK", "QWK_lo", "QWK_hi", "accuracy",
            "recall_severe", "recall_moderate", "recall_mild", "recall_none"]
    L = [tag + f"Track A MODIS model on 2004 + 2010, scored ONCE ({time.strftime('%Y-%m-%d %H:%M')}; frozen "
         f"{model['frozen_at']}, code {model['code_commit'][:7]}); temporal = training cells, strict = test cells; "
         f"VCI tuned cut-offs tuned on all 24 training years ({len(F0)} rows)", "",
         tab[cols].round(3).to_string(index=False)]
    for y in TEST_YEARS:
        for s_ in ("temporal test", "strict test"):
            d = cm[(cm.year == y) & (cm.set == s_)]
            L.append(f"{y} {s_}: n {len(d)}, model macro F1 {metrics(d.cls.values, d.pred.values)['macro_F1']:.3f}")
    txt = "\n".join(L) + "\n"
    (out_dir / "MA_test.txt").write_text(txt)
    print(txt)


def bridge_cv(out_dir=TAB, frames=None, C=None, tag=""):
    """Descriptive: MODIS VCI tuned (and fixed) LOYO on the 11 Landsat training years, beside A_v2's VHI tuned."""
    out_dir = Path(out_dir)
    if not (out_dir / "MA_search_summary.txt").exists():
        sys.exit("bridge-cv joins labels outside the search: it runs only after `run` (MA_search_summary.txt)")
    guard(out_dir / "MA_bridge_cv.txt")
    frames = training_frames() if frames is None else frames
    F0 = frames["all"]
    C = vci_cum(F0[KEYS]) if C is None else C
    ly = [int(y) for y in S.YEARS]
    tr_keys = S.TR[KEYS].drop_duplicates()
    in_tr = F0[KEYS].merge(tr_keys.assign(_k=1), on=KEYS, how="left")._k.notna().values
    av2 = pd.read_csv(TAB / "A_v2_cv_folds.csv")
    av2 = av2[av2.method.isin(["VHI tuned", "VHI Kogan"])].pivot(index="year", columns="method", values="macro_F1")
    rows = []
    for name, sub in (("MODIS rows (train cells, n_all >= 20)", np.ones(len(F0), bool)),
                      ("same cell-months as s27's 33,642 Landsat rows", in_tr)):
        cls, yr = F0.cls.values.astype(int)[sub], F0.year.values[sub]
        Cs = C[sub]
        for y in ly:
            py, fit = yr == y, np.isin(yr, [z for z in ly if z != y])
            rows.append({"rows": name, "year": y, "n": int(py.sum()),
                         "VCI_tuned": metrics(cls[py], vci_classes(Cs[py], tune_vci(Cs[fit], cls[fit])))["macro_F1"],
                         "VCI_fixed": metrics(cls[py], vci_classes(Cs[py], (20, 30, 40)))["macro_F1"]})
    R = pd.DataFrame(rows).join(av2, on="year")
    L = [tag + "DESCRIPTIVE (not a test, no pass rule): MODIS detrended VCI references in leave-one-year-out on the 11 "
         "Landsat training years (tuned on the other 10 of them), beside A_v2's Landsat VHI references (s15). "
         "Different sensor, inputs and rows; not a comparison under the pass rule.", ""]
    for name, g in R.groupby("rows", sort=False):
        L += [name + ":", g.drop(columns="rows").round(3).to_string(index=False),
              f"means: MODIS VCI tuned {g.VCI_tuned.mean():.3f}, MODIS VCI fixed {g.VCI_fixed.mean():.3f}; A_v2 "
              f"Landsat VHI tuned {g['VHI tuned'].mean():.3f}, VHI Kogan {g['VHI Kogan'].mean():.3f}", ""]
    txt = "\n".join(L)
    (out_dir / "MA_bridge_cv.txt").write_text(txt)
    print(txt)


# ---------------------------------------------------------------- self-test (synthetic / shuffled labels only)
def selftest():
    global FIT_LOG
    t0 = time.time()
    rng = np.random.default_rng(0)

    # 1. vote on class counts equals s13.vote (ties included)
    for _ in range(50):
        ng = int(rng.integers(5, 60))
        gid = np.repeat(np.arange(ng), rng.integers(1, 7, ng))
        pc = rng.integers(0, 4, len(gid))
        a, _n = vote(gid, ng, pc)
        cnt = np.bincount(gid * 4 + pc, minlength=ng * 4).reshape(ng, 4)
        assert np.array_equal(a, vote_counts(cnt))
    check(True, "vote on class counts equals s13.vote on 50 random sets of small groups (many ties)")

    # 2. histogram vote / tuning equal the direct sub-pixel path (s13.vote + s15 tune_cuts loop)
    ng = 400
    npx = rng.integers(20, 40, ng)
    gid = np.repeat(np.arange(ng), npx)
    lvl = rng.uniform(0, 90, ng)
    v = np.clip(np.floor(lvl[gid] + rng.normal(0, 15, len(gid))), 0, 100).astype(int)
    h = np.zeros((ng, 101), int)
    np.add.at(h, (gid, v), 1)
    C = np.zeros((ng, 102), np.int32)
    C[:, 1:] = np.cumsum(h, 1)
    true_cuts = (15, 35, 50)
    y_syn, _n = vote(gid, ng, np.digitize(v, true_cuts))
    for cuts in [(20, 30, 40), (10, 45, 60), (25, 30, 35)]:
        assert np.array_equal(vci_classes(C, cuts), vote(gid, ng, np.digitize(v, cuts))[0])
    df = pd.DataFrame({"cell_id": gid, "year": 2001, "month": 4, "VHI_clip": v.astype(float), "cls": y_syn[gid]})

    def tune_cuts_s15(df_):                                 # s15_models.tune_cuts, verbatim logic
        g = df_.groupby(["cell_id", "year", "month"], sort=True)
        gi, ngr, yy = g.ngroup().values, g.ngroups, g.cls.first().values
        best = (-1, (20, 30, 40))
        for cuts in itertools.combinations(np.arange(10, 65, 5), 3):
            p, n = vote(gi, ngr, np.digitize(df_.VHI_clip.values, cuts))
            f1 = metrics(yy[n >= 5], p[n >= 5])["macro_F1"]
            if f1 > best[0]:
                best = (f1, cuts)
        return best[1]
    y_noisy = np.where(rng.random(ng) < 0.3, rng.integers(0, 4, ng), y_syn)
    t_h, t_s = tune_vci(C, y_noisy), tune_cuts_s15(df.assign(cls=y_noisy[gid]))
    check(tuple(map(int, tune_vci(C, y_syn))) == true_cuts and tuple(map(int, t_h)) == tuple(map(int, t_s)),
          f"VCI tuned: recovers synthetic cuts {true_cuts}; on noisy labels equals the s15 tune_cuts loop ({tuple(map(int, t_h))})")
    yk, _n = vote(gid, ng, np.digitize(v, (20, 30, 40)))
    check(metrics(yk, vci_classes(C, (20, 30, 40)))["macro_F1"] == 1.0,
          "VCI fixed: labels made by a Kogan sub-pixel vote are recovered exactly (macro F1 1.0)")

    # 3. model code equals s27 on s27's own Landsat frame (shuffled labels; VARS = s27's five variables)
    T = S.TR.copy()
    perm = rng.permutation(len(T))
    T["cls"], T["spei3"] = T.cls.values[perm], T.spei3.values[perm]
    fit = T.year.isin(S.YEARS[1:]).values
    pr = (T.year == S.YEARS[0]).values
    same = all(np.allclose(model_pred(k, T, fit, pr, S.VARS), S.model_pred(k, T, fit, pr), rtol=0, atol=1e-12)
               for k in ("R2", "R6", "R8", "T2"))
    same_fa = np.array_equal(fit_apply("R8", T, S.YEARS[1:], pr, S.VARS), S.fit_apply("R8", T, S.YEARS[1:], pr))
    check(same and same_fa, "with s27's variables on s27's frame (shuffled labels): R2, R6, R8, T2 predictions and "
                            "R8 fit_apply classes equal s27's exactly")

    # 4. pass rule
    yrs = YEARS
    w20 = [y for y in yrs if y not in NEAR_NONE]
    refs = pd.DataFrame({r: 0.30 for r in REFS}, index=yrs)
    refs["calendar"] = 0.25
    refs["VCI tuned"] = 0.32
    for nwin, exp in ((14, True), (13, False)):
        nest = pd.Series(0.30, index=yrs)
        nest.loc[w20[:nwin]] = 0.40
        nest.loc[NEAR_NONE] = 0.40 if nwin == 13 else 0.30            # near-none wins do not count
        vv = verdict(nest, refs, yrs)
        assert vv["passed"] == exp and vv["wins_win_folds"] == nwin and vv["best_reference"] == "VCI tuned", vv
    x_eq = ((0.32 + 0.03) * 24 - 2 * 0.3199 - 4 * (0.32 + 0.03)) / 18   # 18 wins, mean exactly at the margin
    for eps, exp in ((-1e-6, False), (1e-6, True)):
        nest = pd.Series(x_eq + eps, index=yrs)
        nest.loc[w20[:2]] = 0.3199
        nest.loc[NEAR_NONE] = 0.32 + 0.03
        vv = verdict(nest, refs, yrs)
        assert vv["passed"] == exp and vv["wins_win_folds"] == 18, (eps, vv)
    check(True, "pass rule: 14/20 strict wins pass, 13/20 fail (near-all-none wins never count), the mean margin "
                "+0.03 is binding, the best reference is the one with the highest 24-fold mean")

    # 5. real MODIS inputs + year-block shuffled training labels (never real labels on MODIS features)
    lab = load_labels(YEARS)
    sh = year_block_shuffle(lab, YEARS)
    t1 = time.time()
    frames = training_frames(sh)
    F0 = frames["all"]
    t_frames = time.time() - t1
    check(not any(F.year.isin(TEST_YEARS).any() for F in frames.values()) and set(F0.year) == set(YEARS)
          and all(F[KEYS].equals(F0[KEYS]) for F in frames.values()),
          f"frames: {len(F0)} rows (train cells x {len(YEARS)} years, n_all >= {MIN_N}), no 2004/2010, the three "
          f"mask frames share rows; labels year-block shuffled ({t_frames:.0f} s)")
    try:
        bad = sh.iloc[:5].copy()
        bad["year"] = TEST_YEARS[0]                                     # a synthetic test-year row
        training_frames(pd.concat([sh, bad]))
        refused = False
    except AssertionError:
        refused = True
    check(refused, "a label table containing a test year is refused by the frame builder")
    t1 = time.time()
    C = vci_cum(F0[KEYS])
    t_hist = time.time() - t1
    check(np.array_equal(C[:, 101], F0.n_all.values),
          f"sub-pixel VCI histograms: valid 'all' sub-pixels per cell-month equal n_all in every row ({t_hist:.0f} s)")

    # 6. the outer year never enters a fit (inner or outer) and is never predicted in the inner loop
    y0 = 2015
    sub_years = [2003, 2008, 2012, 2015, 2019, 2023]
    FIT_LOG = []
    sub = {k: F[F.year.isin(sub_years)].reset_index(drop=True) for k, F in frames.items()}
    Fs = sub["all"]
    cls_s, yr_s = Fs.cls.values.astype(int), Fs.year.values
    others = [z for z in sub_years if z != y0]
    fa = make_fa(sub)
    inner_ok = True
    for name in CONFIGS:
        FIT_LOG.clear()
        for j in others:
            fa[name]([z for z in others if z != j], yr_s == j)
        inner_ok &= all(y0 not in f and y0 not in p for f, p in FIT_LOG) and len(FIT_LOG) > 0
        FIT_LOG.clear()
        fa[name](others, yr_s == y0)
        inner_ok &= all(y0 not in f for f, p in FIT_LOG)
    FIT_LOG = None
    check(inner_ok, f"fit log ({len(sub_years)}-year subset): outer year {y0} is in no fit of any configuration and "
                    "is never predicted inside the inner loop")
    m0 = yr_s == y0
    scr_lab, scr_all = {}, {}
    rc, rs = rng.integers(0, 4, m0.sum()), rng.normal(size=m0.sum())
    feat = colsets(VARS)
    fcols = feat["FC"] + feat["FP5"] + feat["FPP"]
    for k, F in sub.items():
        G = F.copy()
        G.loc[m0, "cls"], G.loc[m0, "spei3"] = rc, rs
        scr_lab[k] = G
        Hh = G.copy()
        for c in fcols:
            Hh.loc[m0, c] = rng.normal(size=m0.sum()) * 5
        scr_all[k] = Hh
    fa_l, fa_a = make_fa(scr_lab), make_fa(scr_all)
    cls_a = scr_all["all"].cls.values.astype(int)
    same_in = all(np.mean([S.fast_f1(cls_s[yr_s == j], fa[n]([z for z in others if z != j], yr_s == j)) for j in others])
                  == np.mean([S.fast_f1(cls_a[yr_s == j], fa_a[n]([z for z in others if z != j], yr_s == j)) for j in others])
                  for n in CONFIGS)
    same_out = all(np.array_equal(fa[n](others, m0), fa_l[n](others, m0)) for n in CONFIGS)
    check(same_in and same_out, f"outer year {y0}: scrambling its labels and inputs leaves every inner score unchanged; "
                                "scrambling its labels leaves its outer predictions unchanged")
    rf = references(y0, others, cls_s, yr_s, Fs.month.values, C[F0.year.isin(sub_years).values])
    rf2 = references(y0, others, scr_lab["all"].cls.values.astype(int), yr_s, Fs.month.values,
                     C[F0.year.isin(sub_years).values])
    check(all(np.array_equal(rf[k], rf2[k]) for k in REFS), f"references for {y0} do not depend on {y0}'s labels")

    # 7. timings on the full 24-year frame -> run estimate
    tim = {}
    pr0 = (F0.year == YEARS[0]).values
    for name, (mask, kind) in CONFIGS.items():
        t1 = time.time()
        fit_apply(kind, frames[mask], YEARS[1:], pr0)                  # 23 fit years: 24 model fits + tune
        tim[name] = time.time() - t1
    t1 = time.time()
    references(YEARS[0], YEARS[1:], F0.cls.values.astype(int), F0.year.values, F0.month.values, C)
    t_ref = time.time() - t1
    per_fold = sum(tim.values()) * 23 + sum(tim.values()) + t_ref        # 23 inner fit_apply (22 years) + 1 outer
    est = 24 * per_fold / N_JOBS
    print("timing: one fit_apply on 23 fit years: " + ", ".join(f"{k} {v:.1f} s" for k, v in tim.items())
          + f"; references per fold {t_ref:.1f} s; one outer fold ~{per_fold / 60:.1f} min sequential", flush=True)

    # 8. the run path end to end on shuffled labels, 8 folds, temp dirs; guards
    tmp = Path(tempfile.mkdtemp(prefix="s35_selftest_"))
    yrs8 = [2001, 2003, 2007, 2009, 2013, 2017, 2020, 2024]
    s8 = {k: F[F.year.isin(yrs8)].reset_index(drop=True) for k, F in frames.items()}
    C8 = C[F0.year.isin(yrs8).values]
    t1 = time.time()
    I, O, N, v = run_search(s8, C8, yrs8, tmp, tmp, tag="SELFTEST ON SHUFFLED LABELS (not a result)\n",
                            log=lambda *_: None)
    t_run8 = time.time() - t1
    txt = (tmp / "MA_search_summary.txt").read_text()
    check(len(I) == 8 * len(CONFIGS) and len(O) == 8 * (len(CONFIGS) + len(REFS)) and len(N) == 8
          and txt.startswith("SELFTEST") and "declared pass rule" in txt and (tmp / "MA_decision.json").exists(),
          f"run path on shuffled labels (8 folds, 4 workers, {t_run8:.0f} s) wrote inner/outer/nested tables, the "
          f"summary and MA_decision.json to {tmp}")
    y2 = yrs8[2]
    rs = outer_fold(y2, yrs8, s8, C8)                                   # the same fold in this process
    Iy, Oy = I[I.year == y2].set_index("config"), O[O.year == y2].set_index("config")
    seq_ok = all(rs["inner"][k] == Iy.inner_macro_F1[k] and rs["outer"][k]["macro_F1"] == Oy.macro_F1[k]
                 for k in CONFIGS)
    seq_ok &= all(rs["ref"][k]["macro_F1"] == Oy.macro_F1[f"ref: {k}"] for k in REFS)
    check(seq_ok, f"fold {yrs8[2]} recomputed in this process equals the parallel worker's result exactly")
    own = lambda O_: str(O_[~O_.config.str.startswith("ref")].groupby("config").macro_F1.mean().round(3).to_dict())
    check(v["difference"] < 0.03 and not v["passed"],
          f"year-block shuffled labels: no gain over the references (nested {N.macro_F1.mean():.3f}, best reference "
          f"{v['best_reference']} {v['best_reference_mean']:.3f}, difference {v['difference']:+.3f}, not passed); "
          f"own {own(O)}")
    tmp_r = Path(tempfile.mkdtemp(prefix="s35_selftest_rowshuffle_"))   # s33-style row shuffle, same 8 folds
    perm = rng.permutation(len(s8["all"]))
    r8 = {k: F.assign(cls=F.cls.values[perm], spei3=F.spei3.values[perm]) for k, F in s8.items()}
    _, Or, Nr, vr = run_search(r8, C8, yrs8, tmp_r, tmp_r, tag="SELFTEST ON SHUFFLED LABELS (not a result)\n",
                               log=lambda *_: None)
    check(abs(vr["difference"]) < 0.05 and not vr["passed"],
          f"row-shuffled labels (s33 style): nested {Nr.macro_F1.mean():.3f} near the best reference "
          f"{vr['best_reference']} {vr['best_reference_mean']:.3f} (difference {vr['difference']:+.3f}); own {own(Or)}")
    try:
        run_search(s8, C8, yrs8, tmp, tmp)
        refused = False
    except SystemExit:
        refused = True
    check(refused, "run refuses to rerun once MA_search_summary.txt exists")
    dec = json.loads((tmp / "MA_decision.json").read_text())
    dec["passed"] = False
    (tmp / "MA_decision.json").write_text(json.dumps(dec))
    try:
        freeze(tmp, tmp, frames)
        refused = False
    except SystemExit:
        refused = True
    check(refused and not (tmp / "MA_final.joblib").exists(), "freeze refuses when MA_decision.json says not passed")
    for cfg in ("MA3", "MA4", "MA5"):                                          # both model forms, forced 'passed' in temp
        dec.update(passed=True, freeze_config=cfg)
        (tmp / "MA_decision.json").write_text(json.dumps(dec))
        freeze(tmp, tmp, frames)
    P = pd.read_csv(tmp / "MA_test_predictions.csv")
    check(set(P.year) == set(TEST_YEARS) and "cls" not in P.columns and "spei3" not in P.columns
          and set(P.set) == {"temporal test", "strict test"} and (tmp / "MA_final.json").exists(),
          f"freeze (forced 'passed' in temp, shuffled labels): parts reproduce model_pred; {len(P)} test-row "
          "predictions written without labels")
    syn = P[KEYS].copy()                                                # SYNTHETIC test labels, never the real ones
    syn["spei3"] = rng.normal(-0.5, 1.0, len(syn))
    syn["cls"] = np.digitize(syn.spei3, SPEI_CUTS)
    syn["split"] = np.where(P.set == "temporal test", "train", "test")
    Ct = vci_cum(P[KEYS])
    test(tmp, tmp, test_labels=syn, frames=frames, C_train=C, C_test=Ct,
         tag="SELFTEST ON SYNTHETIC TEST LABELS AND SHUFFLED TRAINING LABELS (not a result)\n")
    sc = pd.read_csv(tmp / "MA_test_scores.csv")
    check(len(sc) == 6 and sc.groupby("set").n_cell_months.nunique().eq(1).all(),
          "test (synthetic test-year labels, temp): model, VCI fixed, VCI tuned on the same cell-months per set")
    try:
        test(tmp, tmp, test_labels=syn, frames=frames, C_train=C, C_test=Ct)
        r1 = False
    except SystemExit:
        r1 = True
    try:
        freeze(tmp, tmp, frames)
        r2 = False
    except SystemExit:
        r2 = True
    check(r1 and r2, "test refuses to rerun; freeze refuses once MA_test_scores.csv exists")
    tmp2 = Path(tempfile.mkdtemp(prefix="s35_selftest_bcv_"))
    try:
        bridge_cv(tmp2, frames, C)
        r3 = False
    except SystemExit:
        r3 = True
    (tmp2 / "MA_search_summary.txt").write_text("selftest\n")
    bridge_cv(tmp2, frames, C, tag="SELFTEST ON SHUFFLED LABELS (not a result)\n")
    try:
        bridge_cv(tmp2, frames, C)
        r4 = False
    except SystemExit:
        r4 = True
    check(r3 and r4 and (tmp2 / "MA_bridge_cv.txt").exists(),
          "bridge-cv refuses before `run`, runs once (shuffled labels, temp), refuses to rerun")
    print(f"run estimate: 24 outer folds x ~{per_fold / 60:.1f} min / {N_JOBS} workers ~ {est / 60:.0f} min "
          f"(+ ~{t_frames + t_hist:.0f} s loading); the 8-fold selftest run took {t_run8:.0f} s; "
          f"selftest total {(time.time() - t0) / 60:.1f} min", flush=True)
    print("selftest: all checks PASSED")


def run():
    guard(TAB / "MA_search_summary.txt")
    t0 = time.time()
    frames = training_frames()
    for F in frames.values():
        assert not F.year.isin(TEST_YEARS).any() and set(F.year) == set(YEARS)
    C = vci_cum(frames["all"][KEYS])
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
    elif mode == "bridge-cv":
        bridge_cv()
    else:
        sys.exit("usage: python s35_modis_search.py selftest | run | freeze | test | bridge-cv")
