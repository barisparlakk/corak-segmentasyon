"""Phase 3, Track D: rainfed masking (declared in docs/spec.md, "Phase 3" / "Track D"; exploratory, 11 spent folds).

Cell-month and province-month means are rebuilt from the rainfed/pasture pixels only (WorldCover grass 30 or crop
40, and not `irrigated_proxy` from s11); `irrigated_proxy` is used as a pixel MASK for feature construction, never as
a feature. The rows are exactly s27's 33,642 training cell-months, so the references stay identical.

  R8   s27's R8 on the all-pixel means (the incumbent; s27.TR unchanged)
  DR1  R8 on rainfed cell AND rainfed province means (c_*, p_*, pp_* rebuilt)
  DR2  R8 on rainfed province means (p_*, pp_*) and all-pixel cell means (c_*)

Every configuration is fitted with s27.fit_apply("R8", frame, ...) on a modified COPY of s27.TR whose c_/p_/pp_
columns are replaced (same names), so s27's code path is reused without editing s27. A cell-month without a valid
rainfed pixel gets NaN, which s27.design fills with the fit-row mean.

Selection: nested leave-one-year-out over {R8, DR1, DR2}: for each outer year, each configuration's inner score is the
mean macro F1 (s27.fast_f1) of leave-one-year-out within the other 10 years; the highest inner score is selected
(first listed on an exact tie, as s27.search) and its outer score (s13 metrics) is the nested score. Each
configuration's own outer score is also reported. Pass rule (docs/spec.md, Phase 3) against VHI tuned
(A_v2_cv_folds.csv, recomputed and asserted with s27.check_references).

  python s33_rainfed.py selftest   builder identity with s27, hand-computed rainfed means, the R8 control against
                                   E2_search, leak tests, the whole pipeline on SHUFFLED labels (temp dir), timings
  python s33_rainfed.py run        the one declared run -> outputs/tables/D_rainfed_{inner,outer,nested}.csv and
                                   D_rainfed_summary.txt (refuses to rerun once the summary exists)

The generic nested loop, verdict and guard here are imported by s34_hybrid.py; this module runs nothing on import
except building s27's inputs.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")                      # n_jobs <= 4 (Phase 3 rule)

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_ARGV = list(sys.argv)
sys.argv = [sys.argv[0], "lib"]                         # s27 builds its inputs and models, and runs no search
import s27_search as S  # noqa: E402
sys.argv = _ARGV
from s13_eval import metrics  # noqa: E402

TAB = S.TAB
PRE = "D_rainfed"
CONFIGS = ["R8", "DR1", "DR2"]                          # listing order: ties go to the first (the incumbent)
LAG1 = [f"{z}_lag1" for z in S.ZV]
OK, FAIL = "PASS", "FAIL"


def check(cond, msg):
    print(f"{OK if cond else FAIL}: {msg}", flush=True)
    if not cond:
        sys.exit(1)


# ---------------------------------------------------------------- generic nested LOYO (also used by s34)
def guard(path):
    """Refuse to rerun once the result file exists (as s28 test)."""
    if Path(path).exists():
        sys.exit(f"{Path(path).name} exists: this declared run was already done once; nothing is run again")


def inner_score(fa, cls, yr, others):
    """Mean macro F1 (s27.fast_f1) of leave-one-year-out within `others`; fa(fit_years, pred_rows) -> classes."""
    sc = []
    for j in others:
        pj = yr == j
        sc.append(S.fast_f1(cls[pj], fa([z for z in others if z != j], pj)))
    return float(np.mean(sc))


def nested_cv(configs, cls, yr, years, log=print):
    """configs: {name: fa(fit_years, pred_rows bool) -> classes}, in listing order. Mirrors s27.search: the outer
    year is never in any inner fit or inner prediction; selection = highest inner mean, first listed on a tie."""
    inner_rows, outer_rows, nested = [], [], []
    for y in years:
        t1 = time.time()
        others = [z for z in years if z != y]
        py = yr == y
        inner, outer = {}, {}
        for name, fa in configs.items():
            inner[name] = inner_score(fa, cls, yr, others)
            mm = metrics(cls[py], fa(others, py))
            outer[name] = mm
            inner_rows.append({"year": y, "config": name, "inner_macro_F1": inner[name]})
            outer_rows.append({"year": y, "config": name, "macro_F1": mm["macro_F1"], "QWK": mm["QWK"]})
        best = max(inner, key=inner.get)                 # first listed on an exact tie (as s27.search)
        nested.append({"year": y, "selected": best, "inner_macro_F1": inner[best],
                       "macro_F1": outer[best]["macro_F1"], "QWK": outer[best]["QWK"]})
        log(f"  outer {y}: inner " + ", ".join(f"{k} {v:.3f}" for k, v in inner.items())
            + f" -> {best} {outer[best]['macro_F1']:.3f}  ({time.time() - t1:.0f} s)")
    return pd.DataFrame(inner_rows), pd.DataFrame(outer_rows), pd.DataFrame(nested)


def verdict(score, ref):
    """Declared pass rule: mean >= reference mean + 0.03 and strictly better in >= 2/3 of the folds."""
    score, ref = np.asarray(score, float), np.asarray(ref, float)
    nm, rm, wins = score.mean(), ref.mean(), int((score > ref).sum())
    return {"mean": nm, "ref_mean": rm, "wins": wins, "n": len(score),
            "passed": bool(nm >= rm + 0.03 and wins >= 2 / 3 * len(score))}


def noise_baseline(cls, yr, years, seed=0):
    """Chance level for the same tune -> classify path: a pure-noise score, cut-offs tuned on the fit years."""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=len(cls))
    out = []
    for y in years:
        fit = np.isin(yr, [z for z in years if z != y])
        py = yr == y
        out.append(metrics(cls[py], S.classify(s[py], S.tune(s[fit], cls[fit])))["macro_F1"])
    return float(np.mean(out))


def shuffle_labels(frames, seed=0):
    """Copies of the frames with (cls, spei3) permuted jointly, row-wise, by ONE permutation shared by all frames."""
    perm = np.random.default_rng(seed).permutation(len(next(iter(frames.values()))))
    out = {}
    for k, F in frames.items():
        G = F.copy()
        G["cls"], G["spei3"] = F.cls.values[perm], F.spei3.values[perm]
        out[k] = G
    return out


def leak_tests(make_configs, frames, years, feat_cols, seed=1):
    """Perturbation tests for one outer year y0 (the first of `years`):
    (a) scrambling y0's labels AND features in every frame leaves every inner score unchanged;
    (b) scrambling y0's labels leaves the outer predictions for y0 unchanged."""
    y0, others = years[0], years[1:]
    rng = np.random.default_rng(seed)
    base = make_configs(frames)
    F0 = next(iter(frames.values()))
    cls, yr = F0.cls.values.astype(int), F0.year.values
    m0 = yr == y0
    scr_lab, scr_all = {}, {}
    rc = rng.integers(0, 4, m0.sum())
    rs = rng.normal(size=m0.sum())
    for k, F in frames.items():
        G = F.copy()
        G.loc[m0, "cls"], G.loc[m0, "spei3"] = rc.astype(F.cls.dtype), rs.astype(F.spei3.dtype)
        scr_lab[k] = G
        H = G.copy()
        for c in feat_cols(H):
            H.loc[m0, c] = (rng.normal(size=m0.sum()) * 5).astype(H[c].dtype)
        scr_all[k] = H
    c_all, c_lab = make_configs(scr_all), make_configs(scr_lab)
    cls_all = next(iter(scr_all.values())).cls.values.astype(int)
    same_inner = all(inner_score(base[n], cls, yr, others) == inner_score(c_all[n], cls_all, yr, others)
                     for n in base)
    same_outer = all(np.array_equal(base[n](others, m0), c_lab[n](others, m0)) for n in base)
    return same_inner, same_outer


def run_pipeline(configs, cls, yr, years, out_dir, pre, extra_cols=None, control=None, log=print):
    """The nested loop and the three tables (the selftest drives this on shuffled labels into a temp dir).
    control(I, O) is asserted BEFORE any table is written."""
    I, O, N = nested_cv(configs, cls, yr, years, log)
    if control is not None:
        assert control(I, O), "control failed: no table written"
    if extra_cols is not None:                           # references per fold (indexed by year)
        N = N.join(extra_cols, on="year")
    out_dir = Path(out_dir)
    I.to_csv(out_dir / f"{pre}_inner.csv", index=False)
    O.to_csv(out_dir / f"{pre}_outer.csv", index=False)
    N.to_csv(out_dir / f"{pre}_nested.csv", index=False)
    return I, O, N


# ---------------------------------------------------------------- Track D inputs
def build_means(f):
    """s27 lines 102-110 and 142, verbatim, on a (masked) pixel table f -> cm, pm, prev."""
    v = f[f.VHI.notna()]
    cm = v.groupby(["cell_id", "year", "month"])[S.VARS].mean()
    pm = v.groupby(["year", "month"])[S.VARS].mean()
    mar = f[f.month == 4].dropna(subset=LAG1)
    cm_m = mar.groupby(["cell_id", "year"])[LAG1].mean().set_axis(S.ZV, axis=1)
    pm_m = mar.groupby("year")[LAG1].mean().set_axis(S.ZV, axis=1)
    cm_m["month"], pm_m["month"] = 3, 3
    cm = pd.concat([cm, cm_m.reset_index().set_index(["cell_id", "year", "month"])]).sort_index()
    pm = pd.concat([pm, pm_m.reset_index().set_index(["year", "month"])]).sort_index()
    prev = pm[pm.index.get_level_values(1) >= 4].groupby(level=0)[S.VARS].mean()
    return cm, pm, prev


def variant(cm, pm, prev):
    """A copy of s27.TR's rows (and labels) with c_/p_ lags 0-2 and pp_ rebuilt from the given means (s27 lines
    113-118, 143-144). Only R8's columns are carried, so a stale all-pixel column cannot be used by accident."""
    T = S.TR[["cell_id", "year", "month", "cls", "spei3", "set"]].copy()
    for lag in (0, 1, 2):
        kc = pd.MultiIndex.from_arrays([T.cell_id, T.year, T.month - lag])
        kp = pd.MultiIndex.from_arrays([T.year, T.month - lag])
        for var in S.VARS:
            T[f"c_{var}_{lag}"] = cm[var].reindex(kc).values
            T[f"p_{var}_{lag}"] = pm[var].reindex(kp).values
    for var in S.VARS:
        T[f"pp_{var}"] = prev[var].reindex(T.year - 1).values
    return T


def rainfed_pixels():
    """S.f (non-buffer pixel table) with the rainfed flag: WorldCover grass/crop and not irrigated_proxy."""
    fl = pd.read_csv(S.DATA / "points" / "points_flags.csv", usecols=["pid", "lc", "irrigated_proxy"])
    f = S.f.merge(fl, on="pid", how="left", validate="m:1")
    assert f.lc.notna().all() and len(f) == len(S.f)
    f["rainfed"] = f.lc.isin([30, 40]) & ~f.irrigated_proxy.astype(bool)
    return f


def frames_D():
    f = rainfed_pixels()
    cm_r, pm_r, prev_r = build_means(f[f.rainfed].drop(columns=["lc", "irrigated_proxy", "rainfed"]))
    dr1 = variant(cm_r, pm_r, prev_r)
    dr2 = variant(S.cm, pm_r, prev_r)                    # all-pixel cell means, rainfed province means
    return {"R8": S.TR, "DR1": dr1, "DR2": dr2}, f, (cm_r, pm_r, prev_r)


def make_configs_D(frames):
    return {n: (lambda fy, pr, F=frames[n]: S.fit_apply("R8", F, fy, pr)) for n in CONFIGS}


R8_COLS = S.FC + S.FP + S.FPP


def r8_control(I, O):
    """R8's inner and outer scores equal s27 round 2's (E2_search) exactly in every fold (as round 3's T8 control)."""
    e2i = pd.read_csv(TAB / "E2_search_inner.csv").query("config == 'R8'").set_index("year").inner_macro_F1.sort_index()
    e2o = pd.read_csv(TAB / "E2_search_outer.csv").query("config == 'R8'").set_index("year").sort_index()
    mi = I.query("config == 'R8'").set_index("year").inner_macro_F1.sort_index()
    mo = O.query("config == 'R8'").set_index("year").sort_index()
    return bool(mi.index.equals(e2i.index) and mo.index.equals(e2o.index)
                and np.allclose(mi, e2i, rtol=0, atol=1e-12) and np.allclose(mo.macro_F1, e2o.macro_F1, rtol=0, atol=1e-12)
                and np.allclose(mo.QWK, e2o.QWK, rtol=0, atol=1e-12))


def feat_cols_D(F):
    return [c for c in R8_COLS if c in F.columns]


def nan_close(a, b, atol=1e-12):
    """Equal up to summation order (hand computations): same NaNs, finite values within atol."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)], rtol=0, atol=atol)


def nan_eq(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])


# ---------------------------------------------------------------- self-test
def selftest():
    t0 = time.time()
    frames, f, (cm_r, pm_r, prev_r) = frames_D()
    print(f"rainfed pixels: {f[['pid', 'rainfed']].drop_duplicates().rainfed.sum()} of {f.pid.nunique()} "
          f"(non-buffer cells); frames built ({time.time() - t0:.0f} s)", flush=True)

    # 1. builder identity: mask = all pixels gives s27's means and s27.TR's R8 columns exactly
    cm_a, pm_a, prev_a = build_means(S.f)
    check(cm_a.index.equals(S.cm.index) and nan_eq(cm_a.values, S.cm.values)
          and pm_a.index.equals(S.pm.index) and nan_eq(pm_a.values, S.pm.values)
          and prev_a.index.equals(S.prev.index) and nan_eq(prev_a.values, S.prev.values),
          "build_means(all pixels) equals s27's cm, pm, prev")
    T_all = variant(cm_a, pm_a, prev_a)
    check(len(T_all) == 33642 and all(nan_eq(T_all[c], S.TR[c]) for c in R8_COLS),
          f"mask = all pixels: the {len(R8_COLS)} R8 columns (c_, p_, pp_) equal s27.TR's on 33,642 rows")
    check(all(len(F) == 33642 and F[["cell_id", "year", "month", "cls", "spei3"]].equals(
        S.TR[["cell_id", "year", "month", "cls", "spei3"]]) for F in frames.values()),
          "R8, DR1, DR2 frames have exactly s27.TR's rows and labels")

    st = pd.read_csv(S.DATA / "points" / "points_flags.csv", usecols=["pid", "stratum"])
    rf_pids = set(st.pid[st.stratum == "rainfed/pasture"]) & set(S.f.pid)
    check(set(f.pid[f.rainfed]) == rf_pids, f"rainfed mask = s11 stratum 'rainfed/pasture' ({len(rf_pids)} pixels in "
                                            f"non-buffer cells)")

    # 2. hand computation of rainfed means (independent plain-mask path)
    rng = np.random.default_rng(0)
    dr1, dr2 = frames["DR1"], frames["DR2"]
    P = {c: f[c].to_numpy() for c in ["cell_id", "year", "month", "VHI", "rainfed"] + S.VARS + LAG1}
    rf_ok = P["rainfed"]
    n_hand = 0
    for i in rng.choice(len(dr1), 6, replace=False):
        r = dr1.iloc[i]
        sel = rf_ok & (P["cell_id"] == r.cell_id) & (P["year"] == r.year) & (P["month"] == r.month) & ~np.isnan(P["VHI"])
        for var in S.VARS:
            h = P[var][sel].mean() if sel.any() else np.nan
            assert nan_close([h], [r[f"c_{var}_0"]]), (i, var, h, r[f"c_{var}_0"])
            n_hand += 1
        selp = rf_ok & (P["year"] == r.year) & (P["month"] == r.month - 2) & ~np.isnan(P["VHI"])
        if r.month - 2 >= 4:
            assert np.isclose(P["TCI"][selp].mean(), r["p_TCI_2"], rtol=0, atol=1e-12), (i, r["p_TCI_2"])
        else:                                            # Feb has no data; March carries only the _z variables
            assert np.isnan(r["p_TCI_2"])
        n_hand += 1
    apr = dr1[dr1.month == 4].iloc[rng.integers(0, (dr1.month == 4).sum())]      # March trick: April's _lag1
    sel = (rf_ok & (P["cell_id"] == apr.cell_id) & (P["year"] == apr.year) & (P["month"] == 4)
           & ~np.isnan(P["NDVI_z_lag1"]) & ~np.isnan(P["LST_TOA_z_lag1"]))
    h = P["NDVI_z_lag1"][sel].mean() if sel.any() else np.nan
    assert nan_close([h], [apr["c_NDVI_z_1"]]) and np.isnan(apr["c_VHI_clip_1"]) and np.isnan(apr["c_NDVI_z_2"])
    yy = int(dr1.year.iloc[rng.integers(0, len(dr1))])
    sp = rf_ok & (P["year"] == yy - 1) & (P["month"] >= 4) & ~np.isnan(P["VHI"])
    mm = [P["VHI_clip"][sp & (P["month"] == m)].mean() for m in range(4, 11) if (sp & (P["month"] == m)).any()]
    pp = dr1.loc[dr1.year == yy, "pp_VHI_clip"].iloc[0]
    assert nan_close([np.mean(mm) if mm else np.nan], [pp]), (yy, mm, pp)
    n_hand += 2
    nan_rows = dr1.c_VHI_clip_0.isna() & S.TR.c_VHI_clip_0.notna()
    if nan_rows.any():
        r = dr1[nan_rows].iloc[0]
        sel = rf_ok & (P["cell_id"] == r.cell_id) & (P["year"] == r.year) & (P["month"] == r.month) & ~np.isnan(P["VHI"])
        assert not sel.any()
    check(True, f"{n_hand} rainfed means equal a hand computation (cell lag 0 x5 vars, province lag 2, April lag-1 "
                f"via March, previous season); cell-months with no valid rainfed pixel -> NaN: "
                f"{int(nan_rows.sum())} rows of 33,642 (filled with the fit mean by s27.design)")
    check(all(nan_eq(dr2[c], S.TR[c]) for c in S.FC) and all(nan_eq(dr2[c], dr1[c]) for c in S.FP + S.FPP)
          and not all(nan_eq(dr1[c], S.TR[c]) for c in S.FP),
          "DR2 = all-pixel cell columns + rainfed province columns; rainfed province columns differ from all-pixel")

    # 3. R8 control: this loop reproduces s27 round 2's R8 in all 11 folds (real labels; R8 only, public numbers)
    cls, yr = S.TR.cls.values.astype(int), S.TR.year.values
    t1 = time.time()
    I8, O8, _ = nested_cv({"R8": make_configs_D(frames)["R8"]}, cls, yr, S.YEARS, log=lambda *_: None)
    t_r8 = (time.time() - t1) / (11 * 11)
    check(r8_control(I8, O8), f"R8 control: inner and outer scores of all 11 folds equal E2_search exactly "
                              f"(own outer mean {O8.macro_F1.mean():.4f})")

    # 4. shuffled labels: leak tests, the whole pipeline, near chance
    sh = shuffle_labels(frames)
    years = S.YEARS[1:6]                                 # leak tests on 5 folds; 2014 left out: a 1-year inner fit on
                                                         # 2014 alone (all pp_ NaN) is a subset artefact
    si, so = leak_tests(make_configs_D, sh, years, feat_cols_D)
    check(si, f"outer year {years[0]}: scrambling its labels and features leaves every inner score unchanged")
    check(so, f"outer year {years[0]}: scrambling its labels leaves the outer predictions unchanged")
    tmp = Path(tempfile.mkdtemp(prefix="s33_selftest_"))
    t1 = time.time()
    years = S.YEARS                                      # the run path itself, all 11 folds, shuffled labels, temp dir
    run(out_dir=tmp, years=years, shuffle_seed=0)
    t_run = time.time() - t1
    I, O, N = (pd.read_csv(tmp / f"{PRE}_{k}.csv") for k in ("inner", "outer", "nested"))
    cls_s = sh["R8"].cls.values.astype(int)
    noise = noise_baseline(cls_s, yr, years)
    om = O.groupby("config").macro_F1.mean()
    txt = (tmp / f"{PRE}_summary.txt").read_text()
    check(len(I) == len(O) == len(years) * 3 and len(N) == len(years) and set(N.selected) <= set(CONFIGS)
          and txt.startswith("SELFTEST ON SHUFFLED LABELS") and "declared pass rule" in txt,
          f"run path on shuffled labels ({len(years)} folds) wrote inner/outer/nested tables and the summary to {tmp}")
    check(abs(om.mean() - noise) < 0.05 and (om < noise + 0.08).all() and N.macro_F1.mean() < noise + 0.08,
          f"shuffled labels near chance: own outer {om.round(3).to_dict()}, nested {N.macro_F1.mean():.3f}; "
          f"noise score through the same tune/classify {noise:.3f}")
    try:
        run(out_dir=tmp, years=years, shuffle_seed=0)
        refused = False
    except SystemExit:
        refused = True
    check(refused, "the run refuses to rerun once its summary exists")

    print(f"timing: one fit_apply on 10 fit years {t_r8:.2f} s; the full 11-fold run path on shuffled labels took "
          f"{t_run:.0f} s (+ s27.check_references, about 30 s, in the real run); "
          f"selftest total {time.time() - t0:.0f} s", flush=True)
    print("selftest: all checks PASSED")


# ---------------------------------------------------------------- summary and the one run
def summary_D(N, O, v, info, shuffled=False):
    own = O.groupby("config")[["macro_F1", "QWK"]].mean().reindex(CONFIGS)
    L = [("SELFTEST ON SHUFFLED LABELS (not a result)\n" if shuffled else "")
         + "Track D, rainfed masking (s33_rainfed.py run; docs/spec.md Phase 3, Track D). EXPLORATORY: the 11 Landsat "
           "folds are spent (searched 31+ times).",
         "Rainfed/pasture stratum = WorldCover grass (30) or crop (40) and not irrigated_proxy (s11), used as a pixel "
         "mask for feature construction, never as a feature.", ""]
    L += [f"{k}: {x}" for k, x in info.items()]
    L += ["", "nested leave-one-year-out selection over R8, DR1, DR2 (inner: mean macro F1 of LOYO in the other 10 years):",
          N.round(3).to_string(index=False), "",
          f"nested procedure: mean macro F1 {v['mean']:.3f} (SD {N.macro_F1.std():.3f}), QWK {N.QWK.mean():.3f}; "
          f"VHI tuned {v['ref_mean']:.3f}; better in {v['wins']}/{v['n']} folds",
          f"declared pass rule (>= VHI tuned + 0.03 and better in >= 2/3 of folds): {'PASSED' if v['passed'] else 'not met'}",
          "", "each configuration's own outer LOYO score (optimistic if the best is picked after the fact):",
          own.round(3).to_string(), "",
          "Disclosures: irrigated_proxy (s11) was derived from all training years' July-August NDVI, the outer year "
          "included (unlabelled satellite data). A rainfed mean needs at least one valid rainfed pixel; a cell-month "
          "without one is filled with the fit-row mean (s27.design). Only R8's columns (c_/p_ lags 0-2, pp_) are "
          "rebuilt. Test years are NOT scored."]
    return "\n".join(L) + "\n"


def run(out_dir=TAB, years=None, shuffle_seed=None):
    """The one declared run (defaults). The selftest calls it with shuffled labels, a fold subset and a temp dir;
    then the reference check (timed separately, read-only) and the E2 control (real labels) are skipped."""
    dry = shuffle_seed is not None
    years = list(S.YEARS if years is None else years)
    out = Path(out_dir) / f"{PRE}_summary.txt"
    guard(out)
    t0 = time.time()
    if not dry:
        S.check_references()                             # the 4 references equal A_v2_cv_folds.csv in every fold
    frames, f, _ = frames_D()
    if dry:
        frames = shuffle_labels(frames, shuffle_seed)
    F0 = frames["R8"]
    cls, yr = F0.cls.values.astype(int), F0.year.values
    refs = pd.read_csv(TAB / "A_v2_cv_folds.csv")
    ref = refs.query("method == 'VHI tuned'").set_index("year")[["macro_F1", "QWK"]].rename(
        columns={"macro_F1": "VHI_tuned", "QWK": "VHI_tuned_QWK"})
    I, O, N = run_pipeline(make_configs_D(frames), cls, yr, years, out_dir, PRE, ref,
                           control=None if dry else r8_control)     # asserted before any table is written
    v = verdict(N.macro_F1, N.VHI_tuned)
    pix = f[["pid", "rainfed"]].drop_duplicates()
    info = {"rows": f"{len(F0)} training cell-months (s27.TR), {len(years)} folds {years[0]}-{years[-1]}",
            "rainfed pixels": f"{int(pix.rainfed.sum())} of {len(pix)} pixels in non-buffer cells",
            "cell-months without a valid rainfed pixel (DR1 cell inputs filled)":
                f"{int((frames['DR1'].c_VHI_clip_0.isna() & S.TR.c_VHI_clip_0.notna()).sum())}",
            "reference check": "skipped (selftest)" if dry else
                "4 rules x 11 folds recomputed (s27.check_references) and equal to A_v2_cv_folds.csv",
            "control": "skipped (selftest)" if dry else "R8 inner and outer scores equal E2_search's R8 in every fold",
            "run time": f"{(time.time() - t0) / 60:.1f} min ({time.strftime('%Y-%m-%d %H:%M')})"}
    txt = summary_D(N, O, v, info, shuffled=dry)
    out.write_text(txt)
    print(txt)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "selftest":
        selftest()
    elif mode == "run":
        run()
    else:
        sys.exit("usage: python s33_rainfed.py selftest | run")
