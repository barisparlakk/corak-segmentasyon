"""Phase 3, Track H: antecedent climate (declared in docs/spec.md, "Phase 3" / "Track H"; exploratory, 11 spent folds).

hybrid: uses climate inputs sharing the label's data source (CHIRPS, ERA5-Land). NOT satellite-only; never the main
model.

Antecedent inputs end at t-3 or earlier, so they share no month with the SPEI-3 window t-2..t of the label:
  spei12_3    SPEI-12 at t-3 (window t-14..t-3): spei3.nc D, 12-month trailing sum, glo_spei, 1991-2020 reference
              (the s16 / s24b recipe)
  smz_3/4/5   root-zone soil moisture z at t-3, t-4, t-5 (soil_moisture_monthly.nc sm_root, z per cell and calendar
              month against 1991-2020, s24b.sm_z)
each as a cell value (cell_id -> iy, ix in cells_split.csv; columns ha_c_*) and a province mean (unweighted mean over
the 547 non-buffer cells of cells_split.csv; columns ha_p_*). Months are indexed by absolute position on the nc time
axis, so April-May lags 4-5 reach back into the previous year correctly.

  H1  R8 + antecedent inputs: 0.5 x province ridge (R2's columns + ha_p_*, alpha 10)
                              + 0.5 x cell ridge (R6's columns + ha_c_* + ha_p_*, alpha 10)
  H2  antecedent only:        0.5 x province ridge (ha_p_*, alpha 10) + 0.5 x cell ridge (ha_c_* + ha_p_*, alpha 10)
  H0  reference, climate persistence: SPEI-3 at t-3 (cell), three cut-offs tuned on the fit years (s27.tune), classify

Selection: nested leave-one-year-out over {H1, H2} (s33.nested_cv, which mirrors s27.search); each configuration's
own outer score is also reported. References per fold: the four A_v2 references (recomputed and asserted with
s27.check_references) and H0 (own leave-one-year-out, cut-offs tuned on the other 10 years). Pass rule (docs/spec.md
Phase 3) against the best of the five by mean macro F1.

  python s34_hybrid.py selftest   date construction of every antecedent column, a perturbation check (garbled
                                  climate after t-3 leaves row t unchanged), H1 without antecedents = R8, H0 recovers
                                  a synthetic cut, leak tests, the whole pipeline on SHUFFLED labels (temp dir), timings
  python s34_hybrid.py run        the one declared run -> outputs/tables/H_hybrid_{inner,outer,nested}.csv and
                                  H_hybrid_summary.txt (refuses to rerun once the summary exists)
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
import xarray as xr  # noqa: E402

_ARGV = list(sys.argv)
sys.argv = [sys.argv[0], "lib"]                         # s27 builds its inputs and models, and runs no search
import s27_search as S  # noqa: E402
import s33_rainfed as G  # noqa: E402                   (generic nested loop, verdict, guard, leak tests)
sys.argv = _ARGV
from config import CLIMATE_DIR  # noqa: E402
from s13_eval import metrics  # noqa: E402
from s03_spei import glo_spei  # noqa: E402
from s24b_validation_sm import sm_z  # noqa: E402

TAB = S.TAB
PRE = "H_hybrid"
LABEL = "hybrid: uses climate inputs sharing the label's data source (CHIRPS, ERA5-Land)"
CONFIGS = ["H1", "H2"]
REFS = ["always none", "calendar", "VHI Kogan", "VHI tuned", "H0"]
# antecedent column -> (source grid, lag in months)
ANTE = {"spei12_3": ("spei12", 3), "smz_3": ("smz", 3), "smz_4": ("smz", 4), "smz_5": ("smz", 5)}
HC = [f"ha_c_{k}" for k in ANTE]                        # cell values
HP = [f"ha_p_{k}" for k in ANTE]                        # province means
H0COL = "h0_spei3_3"
check = G.check


# ---------------------------------------------------------------- climate grids and antecedent columns
def grids(Dv, smv, time_index):
    """Dv: water balance D (time, lat, lon); smv: sm_root (time, lat, lon). Returns the monthly grids used here."""
    t = pd.DatetimeIndex(time_index)
    m, y = t.month.values, t.year.values
    Dda = xr.DataArray(Dv, dims=("time", "lat", "lon"), coords={"time": t})
    out = {"spei12": glo_spei(Dda.rolling(time=12).sum().values, m, y),       # trailing 12-month sum (s16 recipe)
           "spei3": glo_spei(Dda.rolling(time=3).sum().values, m, y)}         # s03 recipe (H0 input)
    sda = xr.DataArray(smv, dims=("time", "lat", "lon"), coords={"time": t})
    out["smz"] = sm_z(sda).values                                             # s24b: z per cell and calendar month
    return out


def load_climate():
    sp = xr.open_dataset(CLIMATE_DIR / "spei3.nc")
    sm = xr.open_dataset(CLIMATE_DIR / "soil_moisture_monthly.nc")
    t = sp.time.to_index()
    assert t.equals(sm.time.to_index()) and t[0] == pd.Timestamp("1991-01-01") and (np.diff(t.year * 12 + t.month) == 1).all()
    return t, sp.D.values, sm.sm_root.values, sp.spei3.values


def row_pos(T, t):
    """Absolute position of each row's month on the nc time axis."""
    pos = (T.year.values - t[0].year) * 12 + (T.month.values - t[0].month)
    assert (t.year.values[pos] == T.year.values).all() and (t.month.values[pos] == T.month.values).all()
    return pos


def antecedents(T, Gd, t, cells):
    """Antecedent columns for the rows of T (cell_id, year, month), and for every column the source window
    (first and last month position on the time axis) used by that row."""
    cells = cells.set_index("cell_id")
    iy, ix = cells.iy.reindex(T.cell_id).values, cells.ix.reindex(T.cell_id).values
    assert not (np.isnan(iy.astype(float)).any() or np.isnan(ix.astype(float)).any())
    nb = cells[cells.split != "buffer"]
    pos = row_pos(T, t)
    out, src = pd.DataFrame(index=T.index), {}
    for k, (g, lag) in ANTE.items():
        p = pos - lag
        assert (p >= 0).all()
        arr = Gd[g]
        prov = arr[:, nb.iy.values, nb.ix.values].mean(axis=1)                   # province: unweighted, non-buffer
        out[f"ha_c_{k}"] = arr[p, iy, ix]
        out[f"ha_p_{k}"] = prov[p]
        width = 12 if g == "spei12" else 1                                        # SPEI-12 covers p-11..p
        src[f"ha_c_{k}"] = src[f"ha_p_{k}"] = (p - width + 1, p)
    out[H0COL] = Gd["spei3"][pos - 3, iy, ix]                                     # SPEI-3 at t-3: window t-5..t-3
    src[H0COL] = (pos - 3 - 2, pos - 3)
    return out, src, pos


def frame_H():
    t, Dv, smv, spei3_nc = load_climate()
    Gd = grids(Dv, smv, t)
    cells = pd.read_csv(CLIMATE_DIR / "cells_split.csv")
    A, src, pos = antecedents(S.TR, Gd, t, cells)
    T = pd.concat([S.TR, A], axis=1)
    assert len(T) == 33642 and T[HC + HP + [H0COL]].notna().all().all(), "missing antecedent values"
    return T, (t, Dv, smv, spei3_nc, Gd, cells, src, pos)


# ---------------------------------------------------------------- models
def cell_ridge(D, cols, fit, pred):
    """As s27 R6: ridge (alpha 10) of the cell's SPEI-3 on standardised cell-month inputs (s27.design)."""
    from sklearn.linear_model import Ridge
    A = S.design(D, cols, fit, True)
    return Ridge(alpha=10.0).fit(A[fit], D.spei3[fit]).predict(A[pred])


def h_pred(name, D, fit, pred, hc=HC, hp=HP):
    """Predicted SPEI-3 for the rows `pred`, fitted on rows `fit`. With hc = hp = [] H1 is exactly R8."""
    if name == "H1":
        prov = S.prov_ridge(D, S.FP + S.FPP + hp, 10.0, fit, pred)
        cell = cell_ridge(D, S.FC + S.FP + hc + hp, fit, pred)
    elif name == "H2":
        prov = S.prov_ridge(D, hp, 10.0, fit, pred)
        cell = cell_ridge(D, hc + hp, fit, pred)
    else:
        raise ValueError(name)
    return 0.5 * prov + 0.5 * cell


def fit_apply(predfn, D, fit_years, pred_rows):
    """s27.fit_apply with a model function: cut-offs tuned on out-of-fold predictions inside the fit years."""
    fit = D.year.isin(fit_years).values
    oof = np.full(len(D), np.nan)
    for j in fit_years:
        oof[(D.year == j).values] = predfn(D, fit & (D.year != j).values, (D.year == j).values)
    cuts = S.tune(oof[fit], D.cls.values[fit])
    return S.classify(predfn(D, fit, pred_rows), cuts)


def h0_classes(D, fit_years, pred_rows, return_cuts=False):
    """H0: SPEI-3 at t-3 (cell), three cut-offs tuned on the fit years (as s27's S configurations)."""
    fit = D.year.isin(fit_years).values
    s = D[H0COL].values
    cuts = S.tune(s[fit], D.cls.values[fit].astype(int))
    p = S.classify(s[pred_rows], cuts)
    return (p, cuts) if return_cuts else p


def make_configs_H(frames):
    F = frames["H"]
    return {n: (lambda fy, pr, n=n: fit_apply(lambda D, f_, p_: h_pred(n, D, f_, p_), F, fy, pr)) for n in CONFIGS}


def feat_cols_H(F):
    return [c for c in S.FC + S.FP + S.FPP + HC + HP + [H0COL] if c in F.columns]


def h0_folds(T, years):
    out = []
    cls, yr = T.cls.values.astype(int), T.year.values
    for y in years:
        py = yr == y
        mm = metrics(cls[py], h0_classes(T, [z for z in years if z != y], py))
        out.append({"year": y, "H0": mm["macro_F1"], "H0_QWK": mm["QWK"]})
    return pd.DataFrame(out).set_index("year")


# ---------------------------------------------------------------- self-test
def selftest():
    t0 = time.time()
    T, (t, Dv, smv, spei3_nc, Gd, cells, src, pos) = frame_H()
    print(f"antecedent frame built: {len(T)} rows, columns {HC + HP + [H0COL]} ({time.time() - t0:.0f} s)", flush=True)

    # 1. recipes and indexing
    check(np.allclose(Gd["spei3"], spei3_nc, equal_nan=True, rtol=0, atol=1e-9),
          "SPEI-3 recomputed from spei3.nc D (s03 recipe) equals spei3.nc spei3")
    lab0 = Gd["spei3"][pos, cells.set_index("cell_id").iy.reindex(T.cell_id).values,
                       cells.set_index("cell_id").ix.reindex(T.cell_id).values]
    check(np.allclose(lab0, T.spei3.values, rtol=0, atol=1e-6),
          "the grid at lag 0 equals the label spei3 of every s27.TR row (cell and month indexing)")
    k = 300
    acc = xr.DataArray(Dv, dims=("time", "lat", "lon")).rolling(time=12).sum().values
    check(np.allclose(acc[k], Dv[k - 11:k + 1].sum(0)) and np.isnan(acc[10]).all(),
          "the 12-month accumulation is trailing (t-11..t)")
    z = Gd["smz"][(t.year >= 1991) & (t.year <= 2020)]
    zm = np.stack([z[t[(t.year >= 1991) & (t.year <= 2020)].month == m].mean(0) for m in range(1, 13)])
    check(np.nanmax(np.abs(zm)) < 1e-9, "sm_root z has mean 0 per cell and calendar month over 1991-2020")

    # 2. date construction: every antecedent value of row (y, m) comes from months <= m-3
    worst = max(int((src[c][1] - pos).max()) for c in src)
    ok = all((src[c][1] <= pos - 3).all() and (src[c][0] <= src[c][1]).all() for c in src)
    spans = {c: (int((pos - src[c][1]).min()), int((pos - src[c][0]).max())) for c in src}
    check(ok and worst <= -3, f"every antecedent column uses only months <= t-3 (latest source month t{worst}); "
                              f"lags used (min, max): {spans}")
    check((T.month.isin([4, 5]) & (t.year.values[pos - 5] == T.year.values - 1)).any()
          and all((t.year.values[pos - lag] * 12 + t.month.values[pos - lag]
                   == T.year.values * 12 + T.month.values - lag).all() for lag in (3, 4, 5)),
          "lags 3-5 cross the year boundary correctly (absolute month positions)")

    # 3. perturbation: garble D and sm_root from T-2 on; rows up to T are unchanged, the next month changes
    rng = np.random.default_rng(0)
    for ty, tm in [(2024, 7), (2026, 4)]:
        tp = int(np.flatnonzero((t.year == ty) & (t.month == tm))[0])
        D2, s2 = Dv.copy(), smv.copy()
        D2[tp - 2:] = rng.normal(0, 100, D2[tp - 2:].shape)
        s2[tp - 2:] = rng.uniform(0, 0.5, s2[tp - 2:].shape)
        A2, _, _ = antecedents(S.TR, grids(D2, s2, t), t, cells)
        cols = HC + HP + [H0COL]
        upto, nxt = pos <= tp, pos == tp + 1
        same = all(np.array_equal(A2.loc[upto, c].values, T.loc[upto, c].values) for c in cols)
        moved = any(not np.allclose(A2.loc[nxt, c].values, T.loc[nxt, c].values) for c in cols) if nxt.any() else True
        check(same and moved, f"garbled climate from {ty}-{tm - 2:02d} on: all {int(upto.sum())} rows up to "
                              f"{ty}-{tm:02d} unchanged in every antecedent column; rows one month later change")

    # 4. H1 without antecedents is R8; this fit_apply is s27.fit_apply
    y0 = S.YEARS[3]
    others = [z for z in S.YEARS if z != y0]
    fit, py = T.year.isin(others).values, (T.year == y0).values
    sh = G.shuffle_labels({"H": T})
    Ts = sh["H"]
    fs = Ts.year.isin(others).values
    check(np.array_equal(h_pred("H1", Ts, fs, py, hc=[], hp=[]), S.model_pred("R8", Ts, fs, py)),
          "H1 with no antecedent columns equals s27.model_pred('R8') exactly (shuffled labels)")
    t1 = time.time()
    a = fit_apply(lambda D, f_, p_: h_pred("H1", D, f_, p_, hc=[], hp=[]), Ts, others, py)
    t_fa = time.time() - t1
    check(np.array_equal(a, S.fit_apply("R8", Ts, others, py)), "fit_apply here equals s27.fit_apply for R8 (shuffled labels)")

    # 5. H0 recovers a synthetic cut
    syn = pd.DataFrame({"year": np.repeat(np.arange(2000, 2010), 2000)})
    syn[H0COL] = rng.normal(size=len(syn))
    syn["cls"] = np.digitize(syn[H0COL] + rng.normal(scale=0.05, size=len(syn)), [-1.0, -0.3, 0.5])
    p, cuts = h0_classes(syn, list(range(2000, 2009)), (syn.year == 2009).values, return_cuts=True)
    check(np.allclose(cuts, [-1.0, -0.3, 0.5], atol=0.15) and np.mean(p == syn.cls.values[syn.year == 2009]) > 0.9,
          f"H0 tuning recovers a synthetic cut: {np.round(cuts, 2)} for true [-1, -0.3, 0.5]")

    # 6. shuffled labels: leak tests, the whole pipeline, near chance
    years = S.YEARS[1:6]                                 # 5 folds; 2014 left out (its pp_ are all NaN, a subset artefact)
    si, so = G.leak_tests(make_configs_H, sh, years, feat_cols_H)
    check(si, f"outer year {years[0]}: scrambling its labels and features leaves every inner score unchanged")
    check(so, f"outer year {years[0]}: scrambling its labels leaves the outer predictions unchanged")
    yr, cls_s = Ts.year.values, Ts.cls.values.astype(int)
    h0 = h0_folds(Ts, years)
    m0 = (Ts.year == years[0]).values
    Tl = Ts.copy()
    Tl.loc[m0, "cls"] = rng.integers(0, 4, m0.sum()).astype(Tl.cls.dtype)
    check(np.array_equal(h0_classes(Ts, years[1:], m0), h0_classes(Tl, years[1:], m0)),
          "H0: scrambling the outer year's labels leaves its predictions unchanged")
    tmp = Path(tempfile.mkdtemp(prefix="s34_selftest_"))
    t1 = time.time()
    years = S.YEARS                                      # the run path itself, all 11 folds, shuffled labels, temp dir
    h0 = h0_folds(Ts, years)
    run(out_dir=tmp, years=years, shuffle_seed=0)
    t_run = time.time() - t1
    I, O, N = (pd.read_csv(tmp / f"{PRE}_{k}.csv") for k in ("inner", "outer", "nested"))
    noise = G.noise_baseline(cls_s, yr, years)
    om = O.groupby("config").macro_F1.mean()
    txt = (tmp / f"{PRE}_summary.txt").read_text()
    check(len(I) == len(O) == len(years) * 2 and len(N) == len(years) and set(N.selected) <= set(CONFIGS)
          and (N.note == LABEL).all() and (O.note == LABEL).all() and np.allclose(N.H0, h0.H0.values)
          and txt.startswith("SELFTEST ON SHUFFLED LABELS") and LABEL.upper() in txt and "declared pass rule" in txt,
          f"run path on shuffled labels ({len(years)} folds) wrote labelled inner/outer/nested tables and the summary "
          f"to {tmp}")
    check(abs(om.mean() - noise) < 0.05 and (om < noise + 0.08).all() and abs(h0.H0.mean() - noise) < 0.08,
          f"shuffled labels near chance: own outer {om.round(3).to_dict()}, nested {N.macro_F1.mean():.3f}, "
          f"H0 {h0.H0.mean():.3f}; noise score through the same tune/classify {noise:.3f}")
    try:
        run(out_dir=tmp, years=years, shuffle_seed=0)
        refused = False
    except SystemExit:
        refused = True
    check(refused, "the run refuses to rerun once its summary exists")
    print(f"timing: one R8 fit_apply on 10 fit years {t_fa:.2f} s; the full 11-fold run path on shuffled labels took "
          f"{t_run:.0f} s (+ s27.check_references, about 30 s, in the real run); "
          f"selftest total {time.time() - t0:.0f} s", flush=True)
    print("selftest: all checks PASSED")


# ---------------------------------------------------------------- summary and the one run
def summary_H(N, O, info, shuffled=False):
    own = O.groupby("config")[["macro_F1", "QWK"]].mean().reindex(CONFIGS)
    rm = N[REFS].mean()
    best = rm.idxmax()                                   # best of the five by mean macro F1 (first listed on a tie)
    v = G.verdict(N.macro_F1, N[best])
    L = [("SELFTEST ON SHUFFLED LABELS (not a result)\n" if shuffled else "") + LABEL.upper(),
         "Track H, antecedent climate (s34_hybrid.py run; docs/spec.md Phase 3, Track H). EXPLORATORY: the 11 Landsat "
         "folds are spent (searched 31+ times). Never the main model.",
         "Antecedent inputs end at t-3: SPEI-12 at t-3 (t-14..t-3), sm_root z at t-3, t-4, t-5; cell values and "
         "province means (unweighted, 547 non-buffer cells).", ""]
    L += [f"{k}: {x}" for k, x in info.items()]
    L += ["", "nested leave-one-year-out selection over H1, H2 (inner: mean macro F1 of LOYO in the other 10 years), "
              "with the five references per fold:",
          N.round(3).to_string(index=False), "",
          "reference means (macro F1): " + ", ".join(f"{k} {x:.3f}" for k, x in rm.items()),
          f"nested procedure: mean macro F1 {v['mean']:.3f} (SD {N.macro_F1.std():.3f}), QWK {N.QWK.mean():.3f}; "
          f"best reference {best} {v['ref_mean']:.3f}; better in {v['wins']}/{v['n']} folds",
          f"declared pass rule (>= best reference + 0.03 and better in >= 2/3 of folds): "
          f"{'PASSED' if v['passed'] else 'not met'}",
          "", "each configuration's own outer LOYO score (optimistic if the best is picked after the fact):",
          own.round(3).to_string(), "",
          "Disclosures: the antecedent inputs share the label's data source (CHIRPS precipitation, ERA5-Land "
          "temperature in PET, ERA5-Land soil moisture). SPEI-12 at t-3 of a fit year y+1 (April-June) covers months "
          "of year y, so for a held-out year y the next year's fit rows carry climate of y's label months: the folds "
          "are not independent of the held-out year's climate. The SPEI-12 and soil-moisture z references (1991-2020) "
          "include 2014-2020, as the label's SPEI-3 reference does. H0 is a reference with three tuned cut-offs "
          "(no selection). Test years are NOT scored."]
    return "\n".join(L) + "\n"


def run(out_dir=TAB, years=None, shuffle_seed=None):
    """The one declared run (defaults). The selftest calls it with shuffled labels, a fold subset and a temp dir;
    then the reference check (timed separately, read-only) is skipped."""
    dry = shuffle_seed is not None
    years = list(S.YEARS if years is None else years)
    out_dir = Path(out_dir)
    out = out_dir / f"{PRE}_summary.txt"
    G.guard(out)
    t0 = time.time()
    if not dry:
        S.check_references()                             # the 4 references equal A_v2_cv_folds.csv in every fold
    T, (t, Dv, smv, spei3_nc, Gd, cells, src, pos) = frame_H()
    assert np.allclose(Gd["spei3"], spei3_nc, equal_nan=True, rtol=0, atol=1e-9)
    assert all((src[c][1] <= pos - 3).all() for c in src)
    if dry:
        T = G.shuffle_labels({"H": T}, shuffle_seed)["H"]
    cls, yr = T.cls.values.astype(int), T.year.values
    a2 = pd.read_csv(TAB / "A_v2_cv_folds.csv")
    refs = a2.pivot(index="year", columns="method", values="macro_F1")[REFS[:4]].join(h0_folds(T, years))
    I, O, N = G.run_pipeline(make_configs_H({"H": T}), cls, yr, years, out_dir, PRE, refs)
    for D_ in (I, O, N):                                 # every table carries the hybrid label
        D_["note"] = LABEL
    I.to_csv(out_dir / f"{PRE}_inner.csv", index=False)
    O.to_csv(out_dir / f"{PRE}_outer.csv", index=False)
    N.to_csv(out_dir / f"{PRE}_nested.csv", index=False)
    info = {"rows": f"{len(T)} training cell-months (s27.TR), {len(years)} folds {years[0]}-{years[-1]}",
            "reference check": "skipped (selftest)" if dry else
                "4 rules x 11 folds recomputed (s27.check_references) and equal to A_v2_cv_folds.csv",
            "date check": "every antecedent column of row (y, m) uses months <= m-3 only (asserted)",
            "run time": f"{(time.time() - t0) / 60:.1f} min ({time.strftime('%Y-%m-%d %H:%M')})"}
    txt = summary_H(N.drop(columns="note"), O, info, shuffled=dry)
    out.write_text(txt)
    print(txt)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "selftest":
        selftest()
    elif mode == "run":
        run()
    else:
        sys.exit("usage: python s34_hybrid.py selftest | run")
