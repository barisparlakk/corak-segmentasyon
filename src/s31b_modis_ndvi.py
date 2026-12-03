"""Phase 3, track A amendment: detrended MODIS NDVI -> NDVI_z and VCI, cell/province-month inputs (label-free).

Declared in docs/spec.md, "Track A data result and amendment", items 2, 6 and 7 (Terra overpass drift: Track A uses
NO LST, TCI or VHI). Reads only s30's MODIS months and static layers, cells_split.csv, test_years_long.json and
s31's sub-pixel masks; NO label (SPEI) is read here, in any mode.

Per sub-pixel and calendar month, for every row year y:
  R = STAT_YEARS minus y (y a statistics year: leave-own-year-out), or all STAT_YEARS (test years 2004, 2010);
  STAT_YEARS = 2000-2026 minus the test years (as s31).
  An OLS line in year is fitted to the sub-pixel's valid NDVI of the years in R (x-bar over those valid years);
  the SAME line detrends y and every year of R, keeping the mean level: d(x) = NDVI(x) - b (x - x-bar).
  mean, SD (ddof 1), min, max of d over R; at least MIN_YEARS = 10 valid years in R, otherwise NaN.
  NDVI_z = (d(y) - mean) / SD;  VCI = 100 (d(y) - min) / (max - min)  (zero SD / range -> NaN; s31 / s10 form).
  Row y's own value therefore enters neither its trend nor its statistics, and test-year values enter nothing.
  With the slope forced to 0 this is exactly s31's loo_stats + indices (checked in the selftest).
Masks (all / cg / rf) are s31's, rebuilt here from the static layers and raw (not detrended) July-August NDVI, and
asserted equal to the masks stored in s31's vhi_subpixel.npz.
Valid sub-pixel: finite VCI and finite NDVI_z (NDVI only; s31 also needed a valid LST). n_all = valid 'all'
sub-pixels in the cell-month; a scored cell-month needs n_all >= 20 (spec A3).
Cell-month means over the mask's valid sub-pixels; province-month means pool the valid sub-pixels of the non-buffer
cells (as s31). Lags 0-5 use the real previous months over all 12 months; pp_{var} = mean over April-October of
year - 1 of the province-month means (2001 uses 2000: MOD13Q1 starts 18 Feb 2000).

Outputs (data/modis/; s31's files are not touched):
  cmn_{all,cg,rf}.csv.gz  April-October 2000-2026 (112,236 rows each): cell_id, year, month, split, n_all, n_mask,
                          lt20, c_{VCI,NDVI_z}_{0..5}, p_{VCI,NDVI_z}_{0..5}, pp_{VCI,NDVI_z}
  basen_{mask}.csv.gz, provn_{mask}.csv   every month, lag 0 (cell / province)
  vci_subpixel.npz        detrended VCI clipped to 0-100 and floored to uint8, 255 = not valid, years x Apr-Oct x
                          580 x 820 (cell = (r//20, c//20)); the floor keeps np.digitize with integer cut-offs exact
  outputs/tables/M2_features_summary.txt; bridge: outputs/tables/M2_bridge.{txt,csv}

  python s31b_modis_ndvi.py selftest   synthetic checks (brute-force polyfit, test years, linear trend, s31 identity)
  python s31b_modis_ndvi.py run        build the features
  python s31b_modis_ndvi.py bridge     MODIS (detrended) vs Landsat cell/province-month VCI and NDVI_z, 2014-2026
"""
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

_ARGV = list(sys.argv)
sys.argv = [sys.argv[0], "lib"]                         # s31 defines its functions and runs nothing
import s31_modis_features as M31  # noqa: E402
sys.argv = _ARGV

from config import CLIMATE_DIR, DATA, ROOT  # noqa: E402

MODE = sys.argv[1] if len(sys.argv) > 1 else "run"
OUT = DATA / "modis"
MDIR = OUT / "months"
TAB = ROOT / "outputs" / "tables"
SUB = M31.SUB
MIN_YEARS = 10
MISS = -32768
YEARS = list(range(2000, 2027))
TEST_YEARS = json.loads((CLIMATE_DIR / "test_years_long.json").read_text())["test_years"]
STAT_YEARS = [y for y in YEARS if y not in TEST_YEARS]
VARS = ["VCI", "NDVI_z"]
LAGS = range(6)
SEASON = list(range(4, 11))
MASKS = ["all", "cg", "rf"]


# ---------------------------------------------------------------- core (covered by the selftest)
def detrended_stats(A, years, stat_years, min_years=MIN_YEARS, detrend=True):
    """A: (Y, P) values for `years` (NaN = missing). For each row year y (see the module docstring): the detrended
    own value d and mean / sd / min / max / n of the detrended reference values, plus the slope b.
    detrend=False forces b = 0 (then mean/sd/min/max equal s31.loo_stats)."""
    k = [years.index(y) for y in stat_years]
    S = A[k].astype("float64")
    ok = np.isfinite(S)
    xs = np.asarray(stat_years, float)[:, None]
    out = {q: np.full(A.shape, np.nan) for q in ("d", "mean", "sd", "min", "max", "n", "slope")}
    for j, y in enumerate(years):
        w = ok.copy()
        if y in stat_years:
            w[stat_years.index(y)] = False                # leave the row's own year out
        n = w.sum(0)
        nn = np.maximum(n, 1)
        xbar = np.where(w, xs, 0.0).sum(0) / nn
        vbar = np.where(w, S, 0.0).sum(0) / nn
        dx = np.where(w, xs - xbar, 0.0)
        if detrend:
            sxx = (dx ** 2).sum(0)
            sxy = (dx * np.where(w, S - vbar, 0.0)).sum(0)
            b = np.where(sxx > 0, sxy / np.where(sxx > 0, sxx, 1.0), 0.0)
        else:
            b = np.zeros(S.shape[1])
        D = np.where(w, S - b * dx, np.nan)               # detrended reference values (mean level kept)
        good = n >= min_years
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanstd(D, 0, ddof=1)
            mn, mx = np.nanmin(D, 0), np.nanmax(D, 0)
        out["d"][j] = np.where(good, A[j] - b * (y - xbar), np.nan)
        out["mean"][j] = np.where(good, vbar, np.nan)
        out["sd"][j] = np.where(good, sd, np.nan)
        out["min"][j] = np.where(good, mn, np.nan)
        out["max"][j] = np.where(good, mx, np.nan)
        out["n"][j] = n
        out["slope"][j] = np.where(good, b, np.nan)
    return out


def ndvi_indices(st):
    """NDVI_z and VCI of the detrended own value (s10 / s31 formulas)."""
    with np.errstate(all="ignore"):
        rn = st["max"] - st["min"]
        z = np.where(st["sd"] > 0, (st["d"] - st["mean"]) / st["sd"], np.nan)
        vci = np.where(rn > 0, 100 * (st["d"] - st["min"]) / rn, np.nan)
    return {"NDVI_z": z, "VCI": vci}


def vci_uint8(vci):
    """Sub-pixel store: clip to 0-100, floor, 255 = not valid."""
    v = np.floor(np.clip(np.nan_to_num(vci, nan=0.0), 0, 100))
    return np.where(np.isfinite(vci), v, 255).astype(np.uint8)


def add_lags(base_c, base_p, rows, vars_=VARS):
    """s31.add_lags with the variable list as an argument (s31's uses its five-variable global)."""
    X = rows.copy()
    t = X.year * 12 + X.month - 1
    for lag in LAGS:
        kc = pd.MultiIndex.from_arrays([X.cell_id, t - lag])
        for var in vars_:
            X[f"c_{var}_{lag}"] = base_c[var].reindex(kc).values
            X[f"p_{var}_{lag}"] = base_p[var].reindex(t - lag).values
    yr, mo = base_p.index // 12, base_p.index % 12 + 1
    prev = base_p[(mo >= 4) & (mo <= 10)].groupby(yr[(mo >= 4) & (mo <= 10)])[vars_].mean()
    for var in vars_:
        X[f"pp_{var}"] = prev[var].reindex(X.year - 1).values
    return X


# ---------------------------------------------------------------- selftest
def brute(A, years, stat_years, min_years):
    out = {q: np.full(A.shape, np.nan) for q in ("d", "mean", "sd", "min", "max", "NDVI_z", "VCI")}
    for j, y in enumerate(years):
        ref = [s for s in stat_years if s != y]
        for p in range(A.shape[1]):
            x = np.array([s for s in ref if np.isfinite(A[years.index(s), p])], float)
            v = np.array([A[years.index(s), p] for s in ref if np.isfinite(A[years.index(s), p])])
            if len(v) < min_years:
                continue
            b, a = np.polyfit(x, v, 1)                    # independent path: numpy's least-squares polyfit
            lvl = v.mean()
            dref = v - (a + b * x) + lvl
            dy = A[j, p] - (a + b * y) + lvl
            out["d"][j, p], out["mean"][j, p], out["sd"][j, p] = dy, dref.mean(), dref.std(ddof=1)
            out["min"][j, p], out["max"][j, p] = dref.min(), dref.max()
            out["NDVI_z"][j, p] = (dy - dref.mean()) / dref.std(ddof=1)
            out["VCI"][j, p] = 100 * (dy - dref.min()) / (dref.max() - dref.min())
    return out


def selftest():
    rng = np.random.default_rng(3)
    yrs = list(range(2000, 2016))
    tests = [2004, 2010]
    stat = [y for y in yrs if y not in tests]                         # 14 statistics years
    P = 300
    A = (0.35 + rng.normal(0, 0.05, P) + rng.normal(0, 0.004, P) * (np.array(yrs)[:, None] - 2000)
         + rng.normal(0, 0.04, (len(yrs), P)))
    A[rng.random(A.shape) < 0.2] = np.nan
    msg = []
    # 1. leave-own-year-out trend + stats equal brute-force np.polyfit (20% NaN, MIN_YEARS 6 and 10)
    nan_n = []
    for mn in (6, 10):
        st, br = detrended_stats(A, yrs, stat, mn), brute(A, yrs, stat, mn)
        ix = ndvi_indices(st)
        for q in ("d", "mean", "sd", "min", "max"):
            assert np.allclose(st[q], br[q], equal_nan=True, rtol=0, atol=1e-10), (q, mn)
        for q in ("NDVI_z", "VCI"):
            assert np.allclose(ix[q], br[q], equal_nan=True, rtol=0, atol=1e-7), (q, mn)
        nan_n.append(int(np.isnan(st["mean"]).sum()))
    assert 0 <= nan_n[0] < nan_n[1], nan_n
    msg.append("LOO trend, detrended value, mean/SD/min/max, NDVI_z and VCI equal brute-force np.polyfit "
               f"({P} sub-pixels, 20% NaN, MIN_YEARS 6 and 10)")
    # 2. test years never enter any trend or statistic; the own year never enters its own
    A2 = A.copy()
    for y in tests:
        A2[yrs.index(y)] = rng.normal(50, 30, P)
    s1, s2 = detrended_stats(A, yrs, stat, 6), detrended_stats(A2, yrs, stat, 6)
    for q in ("mean", "sd", "min", "max", "slope", "n"):
        assert np.array_equal(s1[q], s2[q], equal_nan=True), q
    other = [j for j, y in enumerate(yrs) if y not in tests]
    assert np.array_equal(s1["d"][other], s2["d"][other], equal_nan=True)
    j0 = yrs.index(stat[3])
    A3 = A.copy()
    A3[j0] = rng.normal(50, 30, P)
    s3 = detrended_stats(A3, yrs, stat, 6)
    for q in ("mean", "sd", "min", "max", "slope"):
        assert np.array_equal(s1[q][j0], s3[q][j0], equal_nan=True), q
    msg.append("test-year values (perturbed wildly) change no trend, statistic or other year's detrended value; a "
               "row year's own value never enters its own trend or statistics")
    # 3. a pure linear trend becomes constant (the mean level) after detrending, in every row year (tests too)
    L = 0.3 + 0.01 * (np.array(yrs, float)[:, None] - 2000) + rng.normal(0, 0.05, P)[None, :]
    sl = detrended_stats(L, yrs, stat, 6)
    assert np.allclose(sl["d"], sl["mean"], rtol=0, atol=1e-12) and np.nanmax(sl["sd"]) < 1e-12
    assert np.allclose(sl["slope"], 0.01, rtol=0, atol=1e-12)
    assert np.allclose(sl["mean"][yrs.index(tests[0])], L[[yrs.index(s) for s in stat]].mean(0), atol=1e-12)
    msg.append("a pure linear trend + constant -> detrended value = mean level in every row year, SD 0, slope "
               "recovered")
    # 4. slope forced to 0 equals s31.loo_stats + s31.indices exactly (the s31 convention)
    s0 = detrended_stats(A, yrs, stat, 6, detrend=False)
    o31 = M31.loo_stats(A, yrs, stat, 6)
    for q in ("mean", "sd", "min", "max"):
        assert np.allclose(s0[q], o31[q], equal_nan=True, rtol=0, atol=1e-12), q
    i31 = M31.indices(A, np.full_like(A, 300.0), o31, {q: np.full_like(A, v) for q, v in
                                                       (("mean", 295.0), ("sd", 5.0), ("min", 290.0), ("max", 310.0))})
    i0 = ndvi_indices(s0)
    assert np.allclose(i0["VCI"], i31["VCI"], equal_nan=True, rtol=0, atol=1e-9)
    assert np.allclose(i0["NDVI_z"], i31["NDVI_z"], equal_nan=True, rtol=0, atol=1e-9)
    msg.append("with the slope forced to 0: mean/SD/min/max, VCI and NDVI_z equal s31.loo_stats + s31.indices")
    # 5. MIN_YEARS boundary: exactly MIN_YEARS valid reference years -> finite; one fewer -> NaN
    C = rng.normal(size=(len(yrs), 3))
    keep = [yrs.index(s) for s in stat[:10]]
    C[[i for i in range(len(yrs)) if i not in keep]] = np.nan
    sc = detrended_stats(C, yrs, stat, 10)
    assert np.isfinite(sc["mean"][yrs.index(tests[0])]).all() and np.isnan(sc["mean"][keep[0]]).all()
    assert np.isfinite(sc["mean"][yrs.index(stat[-1])]).all()
    msg.append("MIN_YEARS boundary (10 valid years finite, 9 NaN)")
    # 6. uint8 store and lags
    v = np.array([np.nan, -3.2, 0.0, 19.999, 20.0, 99.7, 100.0, 131.0])
    assert vci_uint8(v).tolist() == [255, 0, 0, 19, 20, 99, 100, 100]
    for x in (-3.2, 19.999, 20.0, 39.5, 131.0):
        assert np.digitize(vci_uint8(np.array([x])).astype(float), [20, 30, 40])[0] == np.digitize([x], [20, 30, 40])[0]
    t_all = np.arange(12 * 2001, 12 * 2003)
    bc = pd.DataFrame({v_: t_all.astype(float) for v_ in VARS},
                      index=pd.MultiIndex.from_arrays([np.full(len(t_all), 7), t_all], names=["cell_id", "t"]))
    bp = pd.DataFrame({v_: 2 * t_all.astype(float) for v_ in VARS}, index=pd.Index(t_all, name="t"))
    X = add_lags(bc, bp, pd.DataFrame({"cell_id": [7], "year": [2002], "month": [4]}))
    t4 = 2002 * 12 + 3
    assert [X[f"c_VCI_{l_}"].iloc[0] for l_ in LAGS] == [t4 - l_ for l_ in LAGS]
    assert X["p_NDVI_z_5"].iloc[0] == 2 * (t4 - 5) and X["pp_VCI"].iloc[0] == 2 * np.mean([2001 * 12 + m - 1 for m in SEASON])
    msg.append("uint8 VCI store (clip, floor, 255) keeps Kogan digitize exact; lags cross the year boundary; pp = "
               "previous April-October mean")
    for m in msg:
        print("PASS:", m)
    print("selftest: all checks PASSED")


# ---------------------------------------------------------------- data
def ndvi_stack(m, P):
    nd = np.full((len(YEARS), len(P)), np.nan)
    for j, y in enumerate(YEARS):
        f = MDIR / f"{y}-{m:02d}.npz"
        if not f.exists():
            assert (y, m) > (2026, 9) or (y, m) == (2000, 1), f"missing month {f.name}"
            continue
        a = np.load(f)["ndvi"].ravel()[P]
        nd[j] = np.where(a == MISS, np.nan, a / 10000.0)
    return nd


def run():
    t0 = time.time()
    split = M31.split
    NY, NX, H, W = M31.NY, M31.NX, M31.H, M31.W
    st = M31.load_static()
    P = np.flatnonzero(st["all"].ravel())
    s78 = []                                              # s31's rf rule on raw July-August NDVI
    for m in (7, 8):
        s78.append(ndvi_stack(m, P)[[YEARS.index(y) for y in STAT_YEARS]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        summer = np.nanmean(np.vstack(s78), 0)
    thr = float(M31.otsu(summer))
    sg = np.zeros(H * W, bool)
    sg[P] = summer > thr
    sg = sg.reshape(H, W)
    st["rf"] = st["cg"] & ~(sg & (st["elev"] < 1500))
    old = np.load(OUT / "vhi_subpixel.npz")
    for k in MASKS:
        assert np.array_equal(st[k], old[f"mask_{k}"]), f"mask {k} differs from s31's"
    masks = {k: st[k] for k in MASKS}
    nb = np.zeros((NY, NX), bool)
    nbs = split[split.split != "buffer"]
    nb[nbs.iy, nbs.ix] = True
    vci_sub = np.full((len(YEARS), len(SEASON), H, W), 255, np.uint8)
    cell_parts = {k: [] for k in MASKS}
    prov_parts = {k: [] for k in MASKS}
    slope_rows = []
    lines = [f"s31b (detrended NDVI only; docs/spec.md Track A amendment items 2, 6, 7). Statistics years "
             f"({len(STAT_YEARS)}): {STAT_YEARS[0]}-{STAT_YEARS[-1]} minus {TEST_YEARS}; MIN_YEARS {MIN_YEARS}",
             f"masks equal s31's (vhi_subpixel.npz): " + ", ".join(f"{k} {int(v.sum())}" for k, v in masks.items())
             + f"; summer-green Otsu threshold {thr:.3f}"]
    tr = np.array([y in STAT_YEARS for y in YEARS])
    for m in range(1, 13):
        nd = ndvi_stack(m, P)
        sn = detrended_stats(nd, YEARS, STAT_YEARS)
        ix = ndvi_indices(sn)
        valid = np.isfinite(ix["VCI"]) & np.isfinite(ix["NDVI_z"])
        full = {}
        for v in VARS:
            g = np.full((len(YEARS), H * W), np.nan, np.float64)
            g[:, P] = np.where(valid, ix[v], np.nan)
            full[v] = g.reshape(len(YEARS), H, W)
        ok = np.zeros((len(YEARS), H * W), bool)
        ok[:, P] = valid
        ok = ok.reshape(len(YEARS), H, W)
        if m in SEASON:
            g = np.full((len(YEARS), H * W), 255, np.uint8)
            g[:, P] = vci_uint8(np.where(valid, ix["VCI"], np.nan))
            vci_sub[:, m - 4] = g.reshape(len(YEARS), H, W)
        cnt = {k: M31.cell_sums(np.zeros(ok.shape), ok & masks[k], NY, NX)[1] for k in MASKS}
        for k in MASKS:
            okm = ok & masks[k]
            sums = {v: M31.cell_sums(np.nan_to_num(full[v]), okm, NY, NX)[0] for v in VARS}
            n = cnt[k]
            for j, y in enumerate(YEARS):
                d = {"cell_id": split.cell_id.values, "year": y, "month": m,
                     "n_all": cnt["all"][j][split.iy, split.ix], "n_mask": n[j][split.iy, split.ix]}
                with np.errstate(all="ignore"):
                    for v in VARS:
                        d[v] = (sums[v][j] / n[j])[split.iy, split.ix]
                cell_parts[k].append(pd.DataFrame(d))
                pn = n[j][nb].sum()
                prov_parts[k].append({"year": y, "month": m, "n_mask": int(pn),
                                      **{v: (sums[v][j][nb].sum() / pn if pn > 0 else np.nan) for v in VARS}})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            jt = YEARS.index(TEST_YEARS[0])
            slope_rows.append({"month": m, "median_slope_per_decade_test_row": float(np.nanmedian(sn["slope"][jt]) * 10),
                               "valid_share_stat_years": float(valid[tr].mean()),
                               "VCI_outside_0_100_stat_years": float(np.mean((ix["VCI"][tr] < -1e-6) | (ix["VCI"][tr] > 100 + 1e-6))),
                               "valid_share_test_years": float(valid[~tr].mean())})
        print(f"month {m:2d}: valid share {valid[tr].mean():.3f}; {time.time() - t0:.0f} s", flush=True)
    rows = split[["cell_id"]].merge(pd.DataFrame([(y, m) for y in YEARS for m in SEASON if (y, m) <= (2026, 9)],
                                                 columns=["year", "month"]), how="cross")
    for k in MASKS:
        bc = pd.concat(cell_parts[k], ignore_index=True)
        bp = pd.DataFrame(prov_parts[k])
        bc.to_csv(OUT / f"basen_{k}.csv.gz", index=False, float_format="%.6g")
        bp.to_csv(OUT / f"provn_{k}.csv", index=False, float_format="%.7g")
        bc["t"] = bc.year * 12 + bc.month - 1
        bp["t"] = bp.year * 12 + bp.month - 1
        X = add_lags(bc.set_index(["cell_id", "t"])[VARS], bp.set_index("t")[VARS], rows)
        X = X.merge(bc[["cell_id", "year", "month", "n_all", "n_mask"]], on=["cell_id", "year", "month"], how="left")
        X = X.merge(split[["cell_id", "split"]], on="cell_id")
        X["lt20"] = X.n_all < 20
        lead = ["cell_id", "year", "month", "split", "n_all", "n_mask", "lt20"]
        X = X[lead + [c for c in X.columns if c not in lead]].sort_values(["year", "month", "cell_id"])
        assert len(X) == 112236, len(X)
        X.to_csv(OUT / f"cmn_{k}.csv.gz", index=False, float_format="%.6g")
        nbr = X.split != "buffer"
        lines.append(f"cmn_{k}: {len(X)} rows ({int(nbr.sum())} non-buffer); n_all < 20 share: all rows "
                     f"{X.lt20.mean():.3f}, non-buffer {X.lt20[nbr].mean():.3f}, train cells x 24 training years "
                     f"{X.lt20[(X.split == 'train') & ~X.year.isin(TEST_YEARS + [2000])].mean():.3f}; c_VCI_0 missing "
                     f"(non-buffer) {X.c_VCI_0[nbr].isna().mean():.3f}; n_mask median (non-buffer) {X.n_mask[nbr].median():.0f}")
        if k == "all":
            old = pd.read_csv(OUT / "cm_all.csv.gz", usecols=["cell_id", "year", "month", "n_all", "p_NDVI_z_0", "p_VCI_0"])
            J = X[["cell_id", "year", "month", "n_all", "p_NDVI_z_0", "p_VCI_0"]].merge(
                old, on=["cell_id", "year", "month"], suffixes=("", "_s31"))
            lines.append(f"  n_all vs s31's (which also needed a valid LST): equal {np.mean(J.n_all == J.n_all_s31):.3f}, "
                         f"larger {np.mean(J.n_all > J.n_all_s31):.3f}, smaller {np.mean(J.n_all < J.n_all_s31):.3f}; "
                         f"lt20 share s31 {np.mean(J.n_all_s31 < 20):.3f} -> s31b {np.mean(J.n_all < 20):.3f}")
            pm = J.groupby(["year", "month"]).first().groupby("year")[["p_NDVI_z_0", "p_NDVI_z_0_s31", "p_VCI_0", "p_VCI_0_s31"]].mean()
            yy = pm.index.values
            st_ = np.isin(yy, STAT_YEARS)
            for c in ("p_NDVI_z_0", "p_NDVI_z_0_s31"):
                b_ = np.polyfit(yy[st_], pm[c].values[st_], 1)[0] * 10
                r_ = np.corrcoef(yy[st_], pm[c].values[st_])[0, 1]
                lines.append(f"  province April-October mean {c}: linear trend over statistics years {b_:+.2f} "
                             f"per decade, r with year {r_:+.2f}")
            lines.append("  per year, April-October mean of province-month values (s31b detrended | s31 raw):")
            for y in yy:
                lines.append(f"    {y}: NDVI_z {pm.loc[y, 'p_NDVI_z_0']:+.2f} | {pm.loc[y, 'p_NDVI_z_0_s31']:+.2f}; "
                             f"VCI {pm.loc[y, 'p_VCI_0']:5.1f} | {pm.loc[y, 'p_VCI_0_s31']:5.1f}")
    np.savez_compressed(OUT / "vci_subpixel.npz", vci=vci_sub, years=np.array(YEARS), months=np.array(SEASON),
                        mask_all=st["all"], mask_cg=st["cg"], mask_rf=st["rf"], sub=SUB,
                        note="detrended VCI (s31b) clipped to 0-100, floored to uint8, 255 = not valid; "
                             "cell = (r//20, c//20); valid = finite VCI and NDVI_z")
    lines.append("per calendar month (sub-pixels of 'all'): " )
    lines.append(pd.DataFrame(slope_rows).round(3).to_string(index=False))
    lines.append(f"run time {time.time() - t0:.0f} s")
    txt = "\n".join(lines)
    print(txt)
    (TAB / "M2_features_summary.txt").write_text(txt + "\n")


def bridge():
    split = M31.split
    ls = pd.read_csv(DATA / "features" / "features.csv.gz", usecols=["pid", "year", "month", "VHI"] + VARS)
    pts = pd.read_csv(DATA / "points" / "points_flags.csv", usecols=["pid", "cell_id"])
    nbc = split[split.split != "buffer"].cell_id
    trc = set(split[split.split == "train"].cell_id)
    ls = ls.merge(pts, on="pid")
    ls = ls[ls.cell_id.isin(nbc) & ls.VHI.notna()]        # s27's pixel rows (valid VHI, non-buffer cells)
    lcm = ls.groupby(["cell_id", "year", "month"])[VARS].mean()
    lpm = ls.groupby(["year", "month"])[VARS].mean()
    res = []
    L = ["Bridge check M2 (label-free): MODIS DETRENDED NDVI (s31b) vs Landsat (not detrended), 2014-2026, "
         "April-October. Landsat cell means as s27 (pixels with a valid VHI, non-buffer cells); cells: train split; "
         "province: non-buffer cells. Pearson r. Column 's31' = the same comparison with s31's un-detrended MODIS."]
    for k in MASKS:
        X = pd.read_csv(OUT / f"cmn_{k}.csv.gz")
        X = X[X.year >= 2014]
        O = pd.read_csv(OUT / f"cm_{k}.csv.gz", usecols=["cell_id", "year", "month"] + [f"{p}_{v}_0" for p in "cp" for v in VARS])
        O = O[O.year >= 2014].set_index(["cell_id", "year", "month"]).add_suffix("_s31")
        X = X.join(O, on=["cell_id", "year", "month"])
        for scored in (False, True):
            C = X[X.cell_id.isin(trc) & (~X.lt20 if scored else True)]
            J = C.join(lcm, on=["cell_id", "year", "month"], how="inner")
            for v in VARS:
                for src, col in (("s31b", f"c_{v}_0"), ("s31", f"c_{v}_0_s31")):
                    a = J[[col, v]].dropna()
                    tag = dict(mask=k, level="cell", rows="n_all>=20" if scored else "all", var=v, modis=src)
                    res.append({**tag, "month": "pooled", "n": len(a), "r": a.corr().iloc[0, 1]})
                    for m, g in a.groupby(J.loc[a.index, "month"]):
                        res.append({**tag, "month": str(m), "n": len(g), "r": g.corr().iloc[0, 1]})
        Pm = X.groupby(["year", "month"])[[f"p_{v}_0" for v in VARS] + [f"p_{v}_0_s31" for v in VARS]].first().join(lpm, how="inner")
        for v in VARS:
            for src, col in (("s31b", f"p_{v}_0"), ("s31", f"p_{v}_0_s31")):
                a = Pm[[col, v]].dropna()
                res.append(dict(mask=k, level="province", rows="all", var=v, modis=src, month="pooled", n=len(a),
                                r=a.corr().iloc[0, 1]))
                for m, g in a.groupby(a.index.get_level_values(1)):
                    res.append(dict(mask=k, level="province", rows="all", var=v, modis=src, month=str(m), n=len(g),
                                    r=g.corr().iloc[0, 1]))
    R = pd.DataFrame(res)
    R.to_csv(TAB / "M2_bridge.csv", index=False, float_format="%.4f")
    g = lambda **q: R.loc[np.logical_and.reduce([R[a] == b for a, b in q.items()])]
    for k in MASKS:
        for v in VARS:
            for rows_ in ("all", "n_all>=20"):
                c = g(mask=k, level="cell", rows=rows_, var=v, modis="s31b")
                c0 = g(mask=k, level="cell", rows=rows_, var=v, modis="s31")
                L.append(f"{k:3s} {v:6s} cell-month, rows {rows_:9s}: pooled r {c[c.month == 'pooled'].r.iloc[0]:.3f} "
                         f"(s31 {c0[c0.month == 'pooled'].r.iloc[0]:.3f}; n {c[c.month == 'pooled'].n.iloc[0]}); by month "
                         + ", ".join(f"{m}: {r:.3f}" for m, r in zip(c.month, c.r) if m != "pooled"))
            p = g(mask=k, level="province", var=v, modis="s31b")
            p0 = g(mask=k, level="province", var=v, modis="s31")
            L.append(f"{k:3s} {v:6s} province-month: pooled r {p[p.month == 'pooled'].r.iloc[0]:.3f} (s31 "
                     f"{p0[p0.month == 'pooled'].r.iloc[0]:.3f}; n {p[p.month == 'pooled'].n.iloc[0]}); by month "
                     + ", ".join(f"{m}: {r:.3f}" for m, r in zip(p.month, p.r) if m != "pooled"))
    L.append("Note: Landsat NDVI_z / VCI are not detrended (s10 climatology over 2014-2026 training years), MODIS "
             "s31b is detrended over 2000-2026; part of any gap is the detrending itself (see the s31 column).")
    txt = "\n".join(L)
    print(txt)
    (TAB / "M2_bridge.txt").write_text(txt + "\n")


if __name__ == "__main__":
    if MODE == "selftest":
        selftest()
    elif MODE == "run":
        run()
    elif MODE == "bridge":
        bridge()
    else:
        sys.exit("usage: python s31b_modis_ndvi.py selftest | run | bridge")
