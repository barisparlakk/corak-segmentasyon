"""Exploratory search E (declared in docs/spec.md, "Exploratory search E", Thu 3 Dec 22:45). NOT a declared test.

14 fixed configurations turn a satellite drought score (low = dry) into 4 classes with 3 cut-offs tuned for macro
F1. Selection is by nested leave-one-year-out CV over the 11 training years; the reported number is the nested
procedure's outer score, compared fold by fold with VHI tuned (A_v2_cv_folds.csv). Test years are scored once only
if the declared pass rule is met.

  python s27_search.py selftest   fast macro F1 equals s13's; cut tuning recovers known cut-offs
  python s27_search.py run        the search (appends to outputs/tables/E_search_*.csv)
  python s27_search.py run2       round 2 (R1-R8, no month one-hot; never scores test years)
  python s27_search.py run3       round 3 (T1-T9, declared in docs/spec.md "Final model"; never scores test years)
  python s27_search.py diag       round-1 diagnostics: M2/M3/M5 without the month one-hot; wins vs QWK and references

Inputs: satellite only (features.csv.gz): cell-month and province-month means of VHI_clip, VCI, TCI, NDVI_z,
LST_TOA_z at t, t-1, t-2 (March = April's _lag1, _z only). Rows: the 33,642 training cell-months of s13/D2.
Round 3 adds province lags 3-5, cell elevation, cell-minus-province anomalies and their 3x3-neighbourhood means.
Importing this module (from s28_final_model.py) builds the inputs and defines the models without running a search.
"""
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd

from config import DATA, ROOT
from s13_eval import CLASSES, SETS, metrics, score_table

MODE = sys.argv[1] if len(sys.argv) > 1 else "run"
TAB, MODELS = ROOT / "outputs" / "tables", ROOT / "outputs" / "models"
VARS = ["VHI_clip", "VCI", "TCI", "NDVI_z", "LST_TOA_z"]
ZV = ["NDVI_z", "LST_TOA_z"]
QGRID = np.linspace(0.05, 0.95, 20)
COMBOS = np.array(list(itertools.combinations(range(20), 3)))
STOP = pd.Timestamp("2026-12-04 08:00")


def fast_f1(y, p):
    """Macro F1 over the classes present in y or p (= s13 metrics), from a 4x4 confusion matrix."""
    c = np.bincount(4 * y + p, minlength=16).reshape(4, 4)
    tp, fp, fn = np.diag(c), c.sum(0) - np.diag(c), c.sum(1) - np.diag(c)
    present = (c.sum(0) + c.sum(1)) > 0
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    return float(f1[present].mean())


def tune(score, y):
    """Three cut-offs from the 20-quantile grid of `score` maximising macro F1 of digitize(score, cuts) vs y."""
    ok = np.isfinite(score)
    grid = np.quantile(score[ok], QGRID)
    q = np.searchsorted(grid, score[ok], side="right")          # number of grid values <= score
    tab = np.zeros((21, 4))
    np.add.at(tab, (q, y[ok]), 1)
    best, bc = -1.0, None
    qv = np.arange(21)
    for i, j, k in COMBOS:
        cls_of_q = (qv > i).astype(int) + (qv > j) + (qv > k)
        conf = np.zeros((4, 4))
        np.add.at(conf, (cls_of_q, slice(None)), tab)              # rows: predicted class
        conf = conf.T                                              # rows: true class
        tp, fp, fn = np.diag(conf), conf.sum(0) - np.diag(conf), conf.sum(1) - np.diag(conf)
        present = (conf.sum(0) + conf.sum(1)) > 0
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)[present].mean()
        if f1 > best:
            best, bc = f1, (grid[i], grid[j], grid[k])
    return np.array(bc)


def classify(score, cuts):
    s = np.where(np.isfinite(score), score, np.nanmedian(score))    # a missing score falls in the middle
    return np.digitize(s, cuts)


# ---------------------------------------------------------------- self-test
if MODE == "selftest":
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = rng.integers(5, 300)
        y, p = rng.integers(0, 4, n), rng.integers(0, 4, n)
        if rng.random() < 0.3:
            p[:] = rng.integers(0, 4)
        assert abs(fast_f1(y, p) - metrics(y, p)["macro_F1"]) < 1e-12
    s = rng.normal(size=20000)
    y = np.digitize(s + rng.normal(scale=0.05, size=s.size), [-1.0, -0.3, 0.5])
    c = tune(s, y)
    assert np.allclose(c, [-1.0, -0.3, 0.5], atol=0.15), c
    print(f"selftest: fast F1 equals s13 on 200 random cases; tuned cuts {np.round(c, 2)} for true [-1, -0.3, 0.5]. OK")
    sys.exit(0)

# ---------------------------------------------------------------- inputs (satellite only)
t0 = time.time()
d = np.load(DATA / "dl" / "corak_dl.npz")
s2 = pd.DataFrame({k[3:]: d[k] for k in d.files if k.startswith("s2_")}).rename(columns={"cell": "cell_id"})
s2["set"] = np.array(SETS)[s2.set]
cells_nb = np.unique(d["py_cell"])                                 # non-buffer cells
f = pd.read_csv(DATA / "features" / "features.csv.gz",
                usecols=["pid", "year", "month", "VHI"] + VARS + [f"{v}_lag1" for v in ZV])
pts = pd.read_csv(DATA / "points" / "points_flags.csv")[["pid", "cell_id"]]
f = f.merge(pts, on="pid")
f = f[f.cell_id.isin(cells_nb)]
v = f[f.VHI.notna()]
cm = v.groupby(["cell_id", "year", "month"])[VARS].mean()
pm = v.groupby(["year", "month"])[VARS].mean()
mar = f[f.month == 4].dropna(subset=[f"{z}_lag1" for z in ZV])
cm_m = mar.groupby(["cell_id", "year"])[[f"{z}_lag1" for z in ZV]].mean().set_axis(ZV, axis=1)
pm_m = mar.groupby("year")[[f"{z}_lag1" for z in ZV]].mean().set_axis(ZV, axis=1)
cm_m["month"], pm_m["month"] = 3, 3
cm = pd.concat([cm, cm_m.reset_index().set_index(["cell_id", "year", "month"])]).sort_index()
pm = pd.concat([pm, pm_m.reset_index().set_index(["year", "month"])]).sort_index()

X = s2[["cell_id", "year", "month", "cls", "spei3", "set"]].copy()
for lag in (0, 1, 2):
    kc = pd.MultiIndex.from_arrays([X.cell_id, X.year, X.month - lag])
    kp = pd.MultiIndex.from_arrays([X.year, X.month - lag])
    for var in VARS:
        X[f"c_{var}_{lag}"] = cm[var].reindex(kc).values
        X[f"p_{var}_{lag}"] = pm[var].reindex(kp).values
for lag in (3, 4, 5):                                              # round 3: longer province lags
    kp = pd.MultiIndex.from_arrays([X.year, X.month - lag])
    for var in VARS:
        X[f"p_{var}_{lag}"] = pm[var].reindex(kp).values
cg = pd.read_csv(DATA / "climate" / "cells.csv", usecols=["cell_id", "iy", "ix", "elev"]).set_index("cell_id")
X = X.join(cg, on="cell_id")
an = cm.sub(pm.reindex(pd.MultiIndex.from_arrays([cm.index.get_level_values(1), cm.index.get_level_values(2)])).values)
an = an.join(cg[["iy", "ix"]], on="cell_id").reset_index().set_index(["iy", "ix", "year", "month"])[VARS]
for lag in (0, 1, 2):
    tot, cnt = np.zeros((len(X), len(VARS))), np.zeros((len(X), len(VARS)))
    for dy, dx in itertools.product((-1, 0, 1), (-1, 0, 1)):           # 3x3 neighbourhood, available cells only
        k = pd.MultiIndex.from_arrays([X.iy + dy, X.ix + dx, X.year, X.month - lag])
        a = an.reindex(k).to_numpy(float)
        tot += np.nan_to_num(a)
        cnt += np.isfinite(a)
    for i, var in enumerate(VARS):
        X[f"a_{var}_{lag}"] = X[f"c_{var}_{lag}"] - X[f"p_{var}_{lag}"]
        X[f"n_{var}_{lag}"] = np.where(cnt[:, i] > 0, tot[:, i] / np.maximum(cnt[:, i], 1), np.nan)
for m in range(4, 11):
    X[f"m{m}"] = (X.month == m).astype(float)
X["c_vhi3"] = X[[f"c_VHI_clip_{l}" for l in (0, 1, 2)]].mean(axis=1)
X["p_vhi3"] = X[[f"p_VHI_clip_{l}" for l in (0, 1, 2)]].mean(axis=1)
X["p_vhi2"] = X[[f"p_VHI_clip_{l}" for l in (0, 1)]].mean(axis=1)
prev = pm[pm.index.get_level_values(1) >= 4].groupby(level=0)[VARS].mean()     # season mean per year
for var in VARS:
    X[f"pp_{var}"] = prev[var].reindex(X.year - 1).values                    # previous season (carry-over)
FPP = [f"pp_{v}" for v in VARS]
FC = [f"c_{v}_{l}" for v in VARS for l in (0, 1, 2)]
FP = [f"p_{v}_{l}" for v in VARS for l in (0, 1, 2)]
FA = [f"a_{v}_{l}" for v in VARS for l in (0, 1, 2)] + ["elev"]       # round 3: anomaly part
FN = [f"n_{v}_{l}" for v in VARS for l in (0, 1, 2)] + ["elev"]       # round 3: smoothed anomaly part
FM = [] if MODE != "run" else [f"m{m}" for m in range(4, 11)]   # diag: no month one-hot
TR = X[X.set == "train"].reset_index(drop=True)
assert len(TR) == 33642, len(TR)
YEARS = sorted(TR.year.unique())
print(f"inputs ready: {len(X)} cell-months ({len(TR)} training), {len(FC) + len(FP) + len(FM)} features "
      f"({time.time() - t0:.0f} s)", flush=True)


# ---------------------------------------------------------------- configurations
def zmonth(D, col, fit):
    """z-score of D[col] within calendar month, mean/SD from the fit rows."""
    st = D.loc[fit].groupby("month")[col].agg(["mean", "std"])
    return ((D[col] - D.month.map(st["mean"])) / D.month.map(st["std"])).values


def score_fn(name):
    def f(D, fit):
        if name == "S1": return D.c_VHI_clip_0.values
        if name == "S2": return D.c_vhi3.values
        if name == "S3": return D.p_VHI_clip_0.values
        if name == "S4": return D.p_vhi2.values
        if name == "S5": return D.p_vhi3.values
        if name == "S6": return 0.5 * D.c_vhi3.values + 0.5 * D.p_vhi3.values
        if name == "S7": return zmonth(D, "p_vhi3", fit)
        if name == "S8": return zmonth(D, "c_vhi3", fit)
        if name == "S9": return 0.5 * zmonth(D, "p_vhi3", fit) + 0.5 * zmonth(D, "c_vhi3", fit)
    return f


def design(D, cols, fit, standardise):
    A = D[cols].to_numpy(float)
    mu = np.nanmean(A[fit], 0)
    A = np.where(np.isnan(A), mu, A)
    if standardise:
        sd = A[fit].std(0)
        A = (A - mu) / np.where(sd > 0, sd, 1)
    return A


def model_pred(name, D, fit, pred):
    """Fit model `name` on rows `fit` (bool), predict SPEI-3 for rows `pred` (bool)."""
    from sklearn.linear_model import Ridge
    if name in ("M1", "M2"):                               # province level
        P = D.groupby(["year", "month"]).agg(**{c: (c, "first") for c in FP + FM})
        tgt = D.loc[fit].groupby(["year", "month"]).spei3.mean()
        A = design(P.reset_index(), FP + FM, P.index.isin(tgt.index), True)
        Pi = pd.Series(np.arange(len(P)), index=P.index)
        m = Ridge(alpha=1.0 if name == "M1" else 10.0).fit(A[Pi.loc[tgt.index].values], tgt.values)
        yp = m.predict(A)
        return yp[Pi.loc[pd.MultiIndex.from_arrays([D.year[pred], D.month[pred]])].values]
    if name == "M3":
        A = design(D, FC + FP + FM, fit, True)
        return Ridge(alpha=10.0).fit(A[fit], D.spei3[fit]).predict(A[pred])
    if name == "M4":
        from xgboost import XGBRegressor
        A = design(D, FC + FP + FM, fit, False)
        m = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.7, colsample_bytree=0.7,
                         min_child_weight=50, tree_method="hist", n_jobs=8, random_state=0)
        return m.fit(A[fit], D.spei3[fit]).predict(A[pred])
    if name == "M5":
        return 0.5 * model_pred("M2", D, fit, pred) + 0.5 * model_pred("M3", D, fit, pred)
    # round 2: province ridge variants (feature set, alpha) and the cell ridge
    lag = [f"p_{v}_{l}" for v in VARS for l in (0, 1, 2)]
    prov = {"R1": (lag, 10.0), "R2": (lag + FPP, 10.0), "R3": (lag, 30.0),
            "R4": ([f"p_{v}_{l}" for v in ["VHI_clip", "VCI", "TCI"] for l in (0, 1, 2)], 10.0),
            "R5": ([f"p_{v}_{l}" for v in ZV for l in (0, 1, 2)], 10.0)}
    prov["T2"] = ([f"p_{v}_{l}" for v in VARS for l in range(6)] + FPP, 10.0)
    if name in prov:
        return prov_ridge(D, *prov[name], fit, pred)
    if name == "R6":
        A = design(D, FC + FP, fit, True)
        return Ridge(alpha=10.0).fit(A[fit], D.spei3[fit]).predict(A[pred])
    if name == "R7":
        return 0.5 * model_pred("R1", D, fit, pred) + 0.5 * model_pred("R6", D, fit, pred)
    if name == "R8":
        return 0.5 * model_pred("R2", D, fit, pred) + 0.5 * model_pred("R6", D, fit, pred)
    # round 3
    r2 = prov["R2"][0]
    if name == "T1":
        return logit_score(D, r2, fit, pred)
    if name == "T3":
        return prov_ridge(D, r2, inner_alpha(D, r2, fit), fit, pred)
    if name in ("T4", "T5", "T6", "T7"):
        cols = FN if name in ("T5", "T7") else FA
        part = prov_ridge(D, r2, inner_alpha(D, r2, fit) if name == "T7" else 10.0, fit, pred)
        return part + anom_ridge(D, cols, 100.0 if name == "T6" else 10.0, fit, pred)
    if name == "T8":
        return model_pred("R8", D, fit, pred)
    if name == "T9":
        return 0.5 * model_pred("T4", D, fit, pred) + 0.5 * model_pred("R6", D, fit, pred)
    raise ValueError(name)


def prov_ridge(D, cols, alpha, fit, pred):
    """Ridge of the province-month mean SPEI-3 (fit rows) on province features; returned for the rows `pred`."""
    from sklearn.linear_model import Ridge
    P = D.groupby(["year", "month"]).agg(**{c: (c, "first") for c in cols})
    tgt = D.loc[fit].groupby(["year", "month"]).spei3.mean()
    A = design(P.reset_index(), cols, P.index.isin(tgt.index), True)
    Pi = pd.Series(np.arange(len(P)), index=P.index)
    yp = Ridge(alpha=alpha).fit(A[Pi.loc[tgt.index].values], tgt.values).predict(A)
    return yp[Pi.loc[pd.MultiIndex.from_arrays([D.year[pred], D.month[pred]])].values]


ALPHAS = [1.0, 3.0, 10.0, 30.0, 100.0]


def inner_alpha(D, cols, fit):
    """T3: alpha from ALPHAS with the lowest province-month squared error, leave-one-year-out within the fit years
    (the same fits as prov_ridge, built once on the province-month table)."""
    from sklearn.linear_model import Ridge
    P = D.groupby(["year", "month"]).agg(**{c: (c, "first") for c in cols})
    tgt = D.loc[fit].groupby(["year", "month"]).spei3.mean()
    yrs = sorted(tgt.index.get_level_values(0).unique())
    Pr = P.reset_index()
    err = np.zeros(len(ALPHAS))
    for j in yrs:
        tj = tgt[tgt.index.get_level_values(0) != j]
        A = design(Pr, cols, P.index.isin(tj.index), True)
        Pi = pd.Series(np.arange(len(P)), index=P.index)
        vj = tgt[tgt.index.get_level_values(0) == j]
        for k, a in enumerate(ALPHAS):
            yp = Ridge(alpha=a).fit(A[Pi.loc[tj.index].values], tj.values).predict(A[Pi.loc[vj.index].values])
            err[k] += float(((yp - vj.values) ** 2).sum())
    return ALPHAS[int(np.argmin(err))]


def anom_ridge(D, cols, alpha, fit, pred):
    """Ridge of the cell's SPEI-3 minus the fit rows' province-month mean, on cell anomaly inputs."""
    from sklearn.linear_model import Ridge
    tgt = D.spei3[fit].values - D.loc[fit].groupby(["year", "month"]).spei3.transform("mean").values
    A = design(D, cols, fit, True)
    return Ridge(alpha=alpha).fit(A[fit], tgt).predict(A[pred])


def logit_score(D, cols, fit, pred):
    """T1: multinomial logistic regression (C 0.1, balanced classes) of the cell class on province features; the
    score is the expected class index. All cells of a province-month share the inputs, so the fit uses one row per
    (province-month, class) weighted by its count, which gives the same likelihood as the cell-level fit."""
    from sklearn.linear_model import LogisticRegression
    A = design(D, cols, fit, True)
    F = D.loc[fit, ["year", "month", "cls"]].assign(r=np.flatnonzero(fit))
    g = F.groupby(["year", "month", "cls"]).agg(r=("r", "first"), n=("r", "size")).reset_index()
    nk = F.cls.value_counts()
    w = g.n.values * (len(F) / (len(nk) * nk.reindex(g.cls).values))     # class_weight "balanced" by hand
    m = LogisticRegression(C=0.1, max_iter=2000).fit(A[g.r.values], g.cls.values, sample_weight=w)
    return m.predict_proba(A[pred]) @ m.classes_


CONFIGS = {"run2": [f"R{i}" for i in range(1, 9)], "run3": [f"T{i}" for i in range(1, 10)]}.get(
    MODE, [f"S{i}" for i in range(1, 10)] + [f"M{i}" for i in range(1, 6)])
PRE = {"run2": "E2_search", "run3": "E3_search"}.get(MODE, "E_search")


def fit_apply(name, D, fit_years, pred_rows):
    """Fit config on fit_years of D (training rows), return classes for pred_rows (bool over D)."""
    fit = D.year.isin(fit_years).values
    if name.startswith("S"):
        s = score_fn(name)(D, fit)
        return classify(s[pred_rows], tune(s[fit], D.cls.values[fit]))
    oof = np.full(len(D), np.nan)
    for j in fit_years:                                    # out-of-fold predictions inside the fit years
        oof[(D.year == j).values] = model_pred(name, D, fit & (D.year != j).values, (D.year == j).values)
    cuts = tune(oof[fit], D.cls.values[fit])
    return classify(model_pred(name, D, fit, pred_rows), cuts)


# ---------------------------------------------------------------- round-1 diagnostics (labelled, not candidates)
if MODE == "diag":
    allref = pd.read_csv(TAB / "A_v2_cv_folds.csv").pivot(index="year", columns="method", values=["macro_F1", "QWK"])
    out = []
    for name in ["M2", "M3", "M5"]:
        for y in YEARS:
            py = (TR.year == y).values
            mm = metrics(TR.cls.values[py], fit_apply(name, TR, [z for z in YEARS if z != y], py))
            out.append({"config": name + " no month", "year": y, "macro_F1": mm["macro_F1"], "QWK": mm["QWK"]})
    O = pd.DataFrame(out)
    L = ["Round-1 diagnostics (s27_search.py diag)", "",
         "1. own outer LOYO score without the month one-hot (with month: M2 0.388, M3 0.372, M5 0.385):",
         O.groupby("config")[["macro_F1", "QWK"]].mean().round(3).to_string(), ""]
    N = pd.read_csv(TAB / "E_search_nested.csv").set_index("year")
    N["VHI_tuned_QWK"] = allref[("QWK", "VHI tuned")]
    N["always_none"] = allref[("macro_F1", "always none")]
    N["calendar"] = allref[("macro_F1", "calendar")]
    win = N.macro_F1 > N.VHI_tuned
    d = N.macro_F1 - N.VHI_tuned
    L += ["2. nested E per fold beside the references:", N.round(3).to_string(), "",
          f"wins on macro F1: {int(win.sum())}/11; of these also better on QWK: {int((win & (N.QWK > N.VHI_tuned_QWK)).sum())}",
          f"3. paired difference E - VHI tuned: mean {d.mean():+.3f}, SD {d.std():.3f}, SE {d.std() / np.sqrt(len(d)):.3f}"]
    txt = "\n".join(L)
    (TAB / "E_round1_diagnostics.txt").write_text(txt + "\n")
    print(txt)
    sys.exit(0)


def check_references():
    """Hard rule: the four reference rules recomputed on the pixel rows equal A_v2_cv_folds.csv in every fold."""
    from s13_eval import MIN_PIX, majority, vote
    s1 = pd.DataFrame({k[3:]: d[k] for k in d.files if k.startswith("s1_")}).rename(
        columns={"cell": "cell_id", "vhi": "VHI_clip"})
    s1["set"] = np.array(SETS)[s1.set]
    tr = s1[s1.set == "train"]

    def tune_cuts(df):                                   # copied from s15_models.py
        g = df.groupby(["cell_id", "year", "month"], sort=True)
        gid, ng, yy = g.ngroup().values, g.ngroups, g.cls.first().values
        best = (-1, (20, 30, 40))
        for cuts in itertools.combinations(np.arange(10, 65, 5), 3):
            p, n = vote(gid, ng, np.digitize(df.VHI_clip.values, cuts))
            f1 = metrics(yy[n >= MIN_PIX], p[n >= MIN_PIX])["macro_F1"]
            if f1 > best[0]:
                best = (f1, cuts)
        return best[1]

    res = []
    for y in YEARS:
        va, other = tr[tr.year == y], tr[tr.year != y]
        cal = other.groupby(["cell_id", "year", "month"]).cls.first().reset_index()
        cal = cal.groupby("month").cls.agg(lambda q: q.value_counts().idxmax())
        pred = {"always none": np.full(len(va), 3), "calendar": va.month.map(cal).values,
                "VHI Kogan": np.digitize(va.VHI_clip, [20, 30, 40]),
                "VHI tuned": np.digitize(va.VHI_clip, tune_cuts(other))}
        for name, p in pred.items():
            c = majority(va.assign(p=p), "p")
            res.append({"year": y, "method": name, **metrics(c.cls.values, c.pred.values)})
    res = pd.DataFrame(res).merge(pd.read_csv(TAB / "A_v2_cv_folds.csv"), on=["year", "method"], suffixes=("", "_s15"))
    assert len(res) == 44 and np.allclose(res.macro_F1, res.macro_F1_s15) and np.allclose(res.QWK, res.QWK_s15), \
        "references differ from A_v2_cv_folds.csv"
    print("references: 4 rules x 11 folds equal A_v2_cv_folds.csv", flush=True)


# ---------------------------------------------------------------- nested LOYO search
def search():
    ref = pd.read_csv(TAB / "A_v2_cv_folds.csv")
    ref = ref[ref.method == "VHI tuned"].set_index("year").macro_F1
    inner_rows, outer_rows, nested = [], [], []
    for y in YEARS:
        t1 = time.time()
        others = [z for z in YEARS if z != y]
        inner = {}
        for name in CONFIGS:
            try:
                sc = []
                for j in others:
                    fy = [z for z in others if z != j]
                    pj = (TR.year == j).values
                    sc.append(fast_f1(TR.cls.values[pj], fit_apply(name, TR, fy, pj)))
                inner[name] = float(np.mean(sc))
                py = (TR.year == y).values
                p = fit_apply(name, TR, others, py)
                mm = metrics(TR.cls.values[py], p)
                outer_rows.append({"year": y, "config": name, "macro_F1": mm["macro_F1"], "QWK": mm["QWK"]})
            except Exception as e:                             # logged, never silently dropped
                inner[name] = np.nan
                outer_rows.append({"year": y, "config": name, "macro_F1": np.nan, "QWK": np.nan, "error": repr(e)})
            inner_rows.append({"year": y, "config": name, "inner_macro_F1": inner[name]})
        best = max((k for k in inner if np.isfinite(inner[k])), key=lambda k: inner[k])
        o = next(r for r in outer_rows if r["year"] == y and r["config"] == best)
        nested.append({"year": y, "selected": best, "inner_macro_F1": inner[best], "macro_F1": o["macro_F1"],
                       "QWK": o["QWK"], "VHI_tuned": ref[y]})
        pd.DataFrame(inner_rows).to_csv(TAB / f"{PRE}_inner.csv", index=False)
        pd.DataFrame(outer_rows).to_csv(TAB / f"{PRE}_outer.csv", index=False)
        pd.DataFrame(nested).to_csv(TAB / f"{PRE}_nested.csv", index=False)
        print(f"  outer {y}: selected {best} (inner {inner[best]:.3f}) -> {o['macro_F1']:.3f} vs VHI tuned {ref[y]:.3f}"
              f"  ({time.time() - t1:.0f} s)", flush=True)
        if pd.Timestamp.now() > STOP:
            print("STOP TIME reached: search incomplete", flush=True)
            sys.exit(1)

    N = pd.DataFrame(nested)
    own = pd.DataFrame(outer_rows).groupby("config")[["macro_F1", "QWK"]].mean().sort_values("macro_F1", ascending=False)
    nm, wins = N.macro_F1.mean(), int((N.macro_F1 > N.VHI_tuned).sum())
    passed = nm >= N.VHI_tuned.mean() + 0.03 and wins >= 2 / 3 * len(N)
    L = [f"Exploratory search {PRE[:2].rstrip('_')} (s27_search.py {MODE}): nested leave-one-year-out selection over {len(CONFIGS)} configurations", "",
         N.round(3).to_string(index=False), "",
         f"nested procedure: mean macro F1 {nm:.3f} (SD {N.macro_F1.std():.3f}), QWK {N.QWK.mean():.3f}; "
         f"VHI tuned {N.VHI_tuned.mean():.3f}; better in {wins}/{len(N)} folds",
         f"declared pass rule (>= +0.03 and >= 2/3 of folds): {'PASSED' if passed else 'not met'}", "",
         "each configuration's own outer score (optimistic if the best is picked after the fact):",
         own.round(3).to_string()]
    if MODE == "run3":                                      # declared control: T8 must reproduce round 2's R8
        r8 = pd.read_csv(TAB / "E2_search_outer.csv").query("config == 'R8'").set_index("year").macro_F1
        t8 = pd.DataFrame(outer_rows).query("config == 'T8'").set_index("year").macro_F1
        same = bool(np.allclose(t8.sort_index().values, r8.sort_index().values, atol=1e-12))
        L += ["", f"control T8 = R8: own outer mean {t8.mean():.4f} vs round 2 {r8.mean():.4f}; identical in every fold: {same}",
              "round 3 was designed after rounds 1-2 (its scores are optimistic); test years are NOT scored here"]
        assert same, "T8 does not reproduce R8"
    if passed and MODE == "run2":
        L += ["", "round 2: test years are NOT scored (declared); the decision is the user's"]
    if passed and MODE == "run":
        chosen = N.selected.value_counts().idxmax()
        allx = X.reset_index(drop=True)
        is_tr = (allx.set == "train").values
        fitm = is_tr                                            # training cells x training years
        sel = allx.set.isin(["temporal test", "strict test"]).values
        D = allx.copy()
        if chosen.startswith("S"):
            s = score_fn(chosen)(D, fitm)
            pred = classify(s[sel], tune(s[fitm], D.cls.values[fitm]))
        else:
            oof = np.full(len(D), np.nan)
            for j in YEARS:
                oof[(D.year == j).values & fitm] = model_pred(chosen, D, fitm & (D.year != j).values, (D.year == j).values & fitm)
            pred = classify(model_pred(chosen, D, fitm, sel), tune(oof[fitm], D.cls.values[fitm]))
        cmx = D.loc[sel, ["cell_id", "year", "month", "cls", "set", "spei3"]].assign(pred=pred)
        sc = score_table(cmx, f"E {chosen}")
        sc.to_csv(TAB / "E_test_scores.csv", index=False)
        L += ["", f"TEST (scored once, configuration chosen most often: {chosen}):", sc.round(3).to_string(index=False)]
    txt = "\n".join(L)
    (TAB / f"{PRE}_summary.txt").write_text(txt + "\n")
    (MODELS / f"{PRE.replace('_search', '')}_decision.json").write_text(json.dumps({"nested_mean": nm, "wins": wins, "passed": bool(passed),
                                                         "selected_per_fold": N.selected.tolist()}, indent=2))
    print(txt)


if __name__ == "__main__" and MODE in ("run", "run2", "run3"):
    if MODE == "run3":
        check_references()
    search()
