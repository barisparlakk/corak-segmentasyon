"""Phase 3, track A3: MODIS pixel anomalies, VHI and cell/province-month inputs, 2000-2026 (label-free).

Declared in docs/spec.md, "Phase 3", Track A, "A3 features". Reads only s30's MODIS months and static layers,
cells_split.csv and test_years_long.json; NO label (SPEI) is read here.

Per sub-pixel and calendar month, NDVI and LST mean, SD (ddof 1), min and max come from the statistics years
STAT_YEARS = 2000-2026 minus the test years (2004, 2010), leaving out the row's own year when it is one of them;
test-year rows use all statistics years. At least MIN_YEARS = 10 valid years, otherwise NaN. Then (as s10):
  NDVI_z = (NDVI - mean) / SD; LST_TOA_z the same for MODIS LST (named LST_TOA_z only so s27's column lists
  apply; it is MODIS LST_Day_1km, not Landsat TOA); VCI = 100 (NDVI - min) / (max - min);
  TCI = 100 (max - LST) / (max - min); VHI = 0.5 VCI + 0.5 TCI; VHI_clip = 0.5 clip(VCI) + 0.5 clip(TCI), 0-100
  (s10's form, so the bridge compares like with like). Zero range or zero SD -> NaN.
Masks (sub-pixel centre inside Malatya, WorldCover v200 fractions from s30):
  all: tree + shrub + grass + crop >= 2/3; cg: crop + grass >= 2/3;
  rf: cg & not (summer-green & elevation < 1500 m), s11's irrigation proxy: summer-green = mean July-August
      NDVI over STAT_YEARS above the Otsu threshold of that mean over the 'all' sub-pixels.
Cell-month means of VARS over the mask's sub-pixels with a finite VHI (as s27), n_all = such sub-pixels in 'all';
province-month means pool the valid sub-pixels of the non-buffer cells (as s27 pools pixels). Lags use the real
previous months (absolute month index, so April's lags 4-5 are December and November of the previous year).
pp_{var} = mean over April-October of year - 1 of the province-month means (s27's previous season).

Outputs (data/modis/): cm_{all,cg,rf}.csv.gz (April-October 2000-2026, 112,236 rows each: cell_id, year, month,
  split, n_all, n_mask, lt20, c_{var}_{0..5}, p_{var}_{0..5}, pp_{var}); base_{mask}.csv.gz (every month, lag 0);
  vhi_subpixel.npz (VHI_clip floored to uint8, 255 = missing, years x Apr-Oct x 580 x 820, plus the masks; floor
  keeps every comparison with an integer cut-off exact, e.g. s13's np.digitize(v, [20, 30, 40]));
  outputs/tables/M_features_summary.txt.

  python s31_modis_features.py selftest   synthetic checks (leave-own-year-out, MIN_YEARS, VHI, test years, cells)
  python s31_modis_features.py run        build the features
  python s31_modis_features.py bridge     MODIS vs Landsat cell-month VHI_clip, 2014-2026, train cells (no labels)
"""
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

from config import CLIMATE_DIR, DATA, ROOT

MODE = sys.argv[1] if len(sys.argv) > 1 else "run"
OUT = DATA / "modis"
MDIR = OUT / "months"
TAB = ROOT / "outputs" / "tables"
SUB = 20
MIN_YEARS = 10
MISS = -32768
YEARS = list(range(2000, 2027))
TEST_YEARS = json.loads((CLIMATE_DIR / "test_years_long.json").read_text())["test_years"]
STAT_YEARS = [y for y in YEARS if y not in TEST_YEARS]                # 25 years, 2000 included (see report)
VARS = ["VHI_clip", "VCI", "TCI", "NDVI_z", "LST_TOA_z"]
LAGS = range(6)
SEASON = list(range(4, 11))
MASKS = ["all", "cg", "rf"]


# ---------------------------------------------------------------- core functions (covered by selftest)
def loo_stats(A, years, stat_years, min_years=MIN_YEARS):
    """A: (Y, P) values for `years` (NaN = missing). For each row year y: mean, SD (ddof 1), min, max and n over
    stat_years minus y (when y is a statistics year) or over all stat_years (otherwise); NaN when n < min_years.
    Values of years outside stat_years never enter any statistic."""
    k = [years.index(y) for y in stat_years]
    S = A[k].astype("float64")
    ok = np.isfinite(S)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        c = np.nanmean(S, 0)                                       # centring keeps the sums well conditioned
    c = np.where(np.isfinite(c), c, 0.0)
    D = np.where(ok, S - c, 0.0)
    n0, s1, s2 = ok.sum(0), D.sum(0), (D ** 2).sum(0)
    lo = np.where(ok, S, np.inf)
    hi = np.where(ok, S, -np.inf)
    i_lo, i_hi = lo.argmin(0), hi.argmax(0)
    cols = np.arange(S.shape[1])
    lo1, hi1 = lo[i_lo, cols], hi[i_hi, cols]
    lo[i_lo, cols], hi[i_hi, cols] = np.inf, -np.inf
    lo2, hi2 = lo.min(0), hi.max(0)                                # second smallest / largest
    out = {q: np.full(A.shape, np.nan) for q in ("mean", "sd", "min", "max", "n")}
    for j, y in enumerate(years):
        if y in stat_years:
            kk = stat_years.index(y)
            own = ok[kk]
            n = n0 - own
            t1 = s1 - D[kk]
            t2 = s2 - D[kk] ** 2
            mn = np.where(own & (i_lo == kk), lo2, lo1)
            mx = np.where(own & (i_hi == kk), hi2, hi1)
        else:
            n, t1, t2, mn, mx = n0, s1, s2, lo1, hi1
        with np.errstate(all="ignore"):
            mu = t1 / n
            var = (t2 - n * mu ** 2) / (n - 1)
        good = n >= min_years
        out["mean"][j] = np.where(good, mu + c, np.nan)
        out["sd"][j] = np.where(good, np.sqrt(np.maximum(var, 0)), np.nan)
        out["min"][j] = np.where(good, mn, np.nan)
        out["max"][j] = np.where(good, mx, np.nan)
        out["n"][j] = n
    return out


def indices(nd, ls, sn, sl):
    """s10's formulas. nd, ls: values; sn, sl: loo_stats dicts of NDVI and LST."""
    with np.errstate(all="ignore"):
        z = lambda x, s: np.where(s["sd"] > 0, (x - s["mean"]) / s["sd"], np.nan)
        rn = sn["max"] - sn["min"]
        rl = sl["max"] - sl["min"]
        vci = np.where(rn > 0, 100 * (nd - sn["min"]) / rn, np.nan)
        tci = np.where(rl > 0, 100 * (sl["max"] - ls) / rl, np.nan)
        return {"NDVI_z": z(nd, sn), "LST_TOA_z": z(ls, sl), "VCI": vci, "TCI": tci,
                "VHI": 0.5 * vci + 0.5 * tci,
                "VHI_clip": 0.5 * np.clip(vci, 0, 100) + 0.5 * np.clip(tci, 0, 100)}


def cell_sums(v, valid, ny, nx):
    """v, valid: (..., ny*SUB, nx*SUB). Sub-pixel (r, c) belongs to cell (r // SUB, c // SUB).
    Returns sums and counts over valid sub-pixels, shape (..., ny, nx)."""
    sh = v.shape[:-2] + (ny, SUB, nx, SUB)
    w = valid.reshape(sh)
    s = np.where(w, v.reshape(sh), 0.0).sum((-3, -1))
    return s, w.sum((-3, -1))


def otsu(x, bins=200):
    """s11's Otsu threshold (copied: s11 runs its checks on import)."""
    x = x[np.isfinite(x)]
    h, e = np.histogram(x, bins=bins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def add_lags(base_c, base_p, rows):
    """base_c: cell table indexed (cell_id, t) with VARS; base_p: province table indexed t; t = 12 year + month - 1.
    rows: DataFrame with cell_id, year, month. Adds c_/p_ lags 0-5 and pp_ (previous April-October)."""
    X = rows.copy()
    t = X.year * 12 + X.month - 1
    for lag in LAGS:
        kc = pd.MultiIndex.from_arrays([X.cell_id, t - lag])
        for var in VARS:
            X[f"c_{var}_{lag}"] = base_c[var].reindex(kc).values
            X[f"p_{var}_{lag}"] = base_p[var].reindex(t - lag).values
    yr, mo = base_p.index // 12, base_p.index % 12 + 1
    prev = base_p[(mo >= 4) & (mo <= 10)].groupby(yr[(mo >= 4) & (mo <= 10)])[VARS].mean()
    for var in VARS:
        X[f"pp_{var}"] = prev[var].reindex(X.year - 1).values
    return X


# ---------------------------------------------------------------- selftest
def brute_stats(A, years, stat_years, min_years):
    out = {q: np.full(A.shape, np.nan) for q in ("mean", "sd", "min", "max")}
    for j, y in enumerate(years):
        ref = [years.index(s) for s in stat_years if s != y]
        for p in range(A.shape[1]):
            v = A[ref, p]
            v = v[np.isfinite(v)]
            if len(v) >= min_years:
                out["mean"][j, p], out["sd"][j, p] = v.mean(), v.std(ddof=1)
                out["min"][j, p], out["max"][j, p] = v.min(), v.max()
    return out


if MODE == "selftest":
    rng = np.random.default_rng(1)
    yrs = list(range(2000, 2012))
    tests = [2003, 2007]
    stat = [y for y in yrs if y not in tests]                        # 10 statistics years
    A = rng.normal(0.4, 0.1, (len(yrs), 400)) + rng.normal(0, 0.05, 400)
    A[rng.random(A.shape) < 0.25] = np.nan
    for mn in (3, 6):
        st, br = loo_stats(A, yrs, stat, mn), brute_stats(A, yrs, stat, mn)
        for q in br:
            assert np.allclose(st[q], br[q], equal_nan=True, atol=1e-12), (q, mn)
    # 1. leave-own-year-out: own year is the extreme -> the second extreme is used
    B = np.tile(np.arange(len(yrs), dtype=float)[:, None], (1, 3))
    st = loo_stats(B, yrs, stat, 3)
    j_last, j_first = yrs.index(stat[-1]), yrs.index(stat[0])
    assert st["max"][j_last, 0] == B[yrs.index(stat[-2]), 0] and st["min"][j_first, 0] == B[yrs.index(stat[1]), 0]
    assert st["max"][yrs.index(tests[0]), 0] == B[j_last, 0]       # test-year row: all statistics years
    assert np.isclose(st["mean"][j_last, 0], np.mean([B[yrs.index(s), 0] for s in stat[:-1]]))
    # 2. MIN_YEARS: exactly min_years reference years -> finite, one fewer -> NaN
    C = rng.normal(size=(len(yrs), 2))
    keep = [yrs.index(s) for s in stat[:6]]
    C[[i for i in range(len(yrs)) if i not in keep], :] = np.nan    # 6 valid statistics years per pixel
    st = loo_stats(C, yrs, stat, 6)
    assert np.isfinite(st["mean"][yrs.index(tests[0])]).all()        # test row: 6 years -> OK
    assert np.isnan(st["mean"][keep[0]]).all()                       # own year left out: 5 < 6 -> NaN
    assert np.isfinite(st["mean"][yrs.index(stat[-1])]).all()        # stat year with no own value: 6 -> OK
    # 3. test years never enter: perturb them wildly, every statistic of every row is unchanged
    A2 = A.copy()
    for y in tests:
        A2[yrs.index(y)] = rng.normal(50, 30, A.shape[1])
    s1, s2 = loo_stats(A, yrs, stat, 3), loo_stats(A2, yrs, stat, 3)
    for q in s1:
        assert np.array_equal(s1[q], s2[q], equal_nan=True), q
    # 4. VHI formulas
    S = lambda m, sd, lo, hi: {"mean": np.array([m]), "sd": np.array([sd]), "min": np.array([lo]), "max": np.array([hi])}
    r = indices(np.array([0.5]), np.array([300.0]), S(0.4, 0.1, 0.3, 0.7), S(295, 5, 290, 310))
    assert np.allclose([r["VCI"][0], r["TCI"][0], r["VHI"][0], r["NDVI_z"][0], r["LST_TOA_z"][0]], [50, 50, 50, 1, 1])
    r = indices(np.array([0.78]), np.array([312.0]), S(0.4, 0.1, 0.3, 0.7), S(295, 5, 290, 310))
    assert np.allclose([r["VCI"][0], r["TCI"][0], r["VHI"][0], r["VHI_clip"][0]], [120, -10, 55, 50])
    r = indices(np.array([0.5]), np.array([300.0]), S(0.4, 0.0, 0.3, 0.3), S(295, 5, 290, 310))
    assert np.isnan(r["VCI"][0]) and np.isnan(r["NDVI_z"][0]) and np.isnan(r["VHI_clip"][0])
    # 5. sub-pixel -> cell aggregation on a non-square grid (2 x 3 cells), against a brute-force loop
    ny, nx = 2, 3
    v = rng.normal(size=(4, ny * SUB, nx * SUB)) + np.arange(nx * SUB)[None, None, :] * 0.1
    valid = rng.random(v.shape) < 0.6
    s, n = cell_sums(v, valid, ny, nx)
    bs, bn = np.zeros((4, ny, nx)), np.zeros((4, ny, nx))
    for k in range(4):
        for rr in range(ny * SUB):
            for cc in range(nx * SUB):
                if valid[k, rr, cc]:
                    bs[k, rr // SUB, cc // SUB] += v[k, rr, cc]
                    bn[k, rr // SUB, cc // SUB] += 1
    assert np.allclose(s, bs) and np.array_equal(n, bn)
    # 6. lags use the real previous months across the year boundary; pp = previous April-October mean
    t_all = np.arange(12 * 2001, 12 * 2003)
    bc = pd.DataFrame({v_: t_all.astype(float) for v_ in VARS},
                      index=pd.MultiIndex.from_arrays([np.full(len(t_all), 7), t_all], names=["cell_id", "t"]))
    bp = pd.DataFrame({v_: 2 * t_all.astype(float) for v_ in VARS}, index=pd.Index(t_all, name="t"))
    X = add_lags(bc, bp, pd.DataFrame({"cell_id": [7], "year": [2002], "month": [4]}))
    t4 = 2002 * 12 + 3
    assert [X[f"c_VHI_clip_{l}"].iloc[0] for l in LAGS] == [t4 - l for l in LAGS]
    assert X["p_NDVI_z_5"].iloc[0] == 2 * (t4 - 5)                    # November 2001
    assert X["pp_TCI"].iloc[0] == 2 * np.mean([2001 * 12 + m - 1 for m in SEASON])
    print("selftest: leave-own-year-out mean/SD/min/max equal brute force (400 pixels, 25% NaN, MIN_YEARS 3 and 6); "
          "own-year extreme replaced by the second; MIN_YEARS boundary; test-year values never enter; VHI, "
          "VHI_clip, zero-range -> NaN; sub-pixel -> cell sums equal a brute-force loop on a 2 x 3-cell grid; "
          "lags cross the year boundary; pp = previous April-October mean. OK")
    sys.exit(0)


# ---------------------------------------------------------------- data
cells = pd.read_csv(CLIMATE_DIR / "cells.csv")
NY, NX = int(cells.iy.max()) + 1, int(cells.ix.max()) + 1
H, W = NY * SUB, NX * SUB
split = pd.read_csv(CLIMATE_DIR / "cells_split.csv")[["cell_id", "iy", "ix", "split"]]


def load_static():
    z = np.load(OUT / "static.npz")
    st = {k: z[k] for k in z.files}
    veg = st["f10"] + st["f20"] + st["f30"] + st["f40"]
    in_cell = np.zeros((NY, NX), bool)
    in_cell[split.iy, split.ix] = True
    base = st["in_aoi"] & np.kron(in_cell, np.ones((SUB, SUB), bool))
    st["all"] = base & (veg >= 2 / 3)
    st["cg"] = base & (st["f30"] + st["f40"] >= 2 / 3)
    return st


def month_stack(m, P):
    """NDVI (unitless) and LST (K) of calendar month m for every year, at the flat sub-pixel indices P."""
    nd = np.full((len(YEARS), len(P)), np.nan)
    ls = np.full((len(YEARS), len(P)), np.nan)
    for j, y in enumerate(YEARS):
        f = MDIR / f"{y}-{m:02d}.npz"
        if not f.exists():
            assert (y, m) > (2026, 9), f"missing month {f.name}"
            continue
        z = np.load(f)
        a, b = z["ndvi"].ravel()[P], z["lst"].ravel()[P]
        nd[j] = np.where(a == MISS, np.nan, a / 10000.0)
        ls[j] = np.where(b == MISS, np.nan, b * 0.02)
    return nd, ls


if MODE == "run":
    t0 = time.time()
    st = load_static()
    P = np.flatnonzero(st["all"].ravel())                            # cg and rf are subsets of all
    print(f"sub-pixels: in cells and AOI {int((st['in_aoi']).sum())}, all {len(P)}, cg {int(st['cg'].sum())}",
          flush=True)
    # summer-green (s11 rule) from the statistics years only
    s78 = []
    for m in (7, 8):
        nd, _ = month_stack(m, P)
        s78.append(nd[[YEARS.index(y) for y in STAT_YEARS]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        summer = np.nanmean(np.vstack(s78), 0)
    thr = float(otsu(summer))
    sg = np.zeros(H * W, bool)
    sg[P] = summer > thr
    sg = sg.reshape(H, W)
    st["rf"] = st["cg"] & ~(sg & (st["elev"] < 1500))
    masks = {k: st[k] for k in MASKS}
    nb = np.zeros((NY, NX), bool)
    nbs = split[split.split != "buffer"]
    nb[nbs.iy, nbs.ix] = True
    vhi_sub = np.full((len(YEARS), len(SEASON), H, W), 255, np.uint8)
    cell_parts = {k: [] for k in MASKS}
    prov_parts = {k: [] for k in MASKS}
    lines = [f"statistics years ({len(STAT_YEARS)}): {STAT_YEARS[0]}-{STAT_YEARS[-1]} minus {TEST_YEARS}; "
             f"MIN_YEARS {MIN_YEARS}",
             f"summer-green Otsu threshold (mean Jul-Aug NDVI, statistics years, 'all' sub-pixels): {thr:.3f}; "
             f"summer-green share of 'all' {float(sg[st['all']].mean()):.3f}, of 'cg' {float(sg[st['cg']].mean()):.3f}",
             "sub-pixels per mask: " + ", ".join(f"{k} {int(v.sum())}" for k, v in masks.items()),
             f"  rf removes {int((st['cg'] & ~st['rf']).sum())} cg sub-pixels (summer-green below 1500 m)"]
    for m in range(1, 13):
        nd, ls = month_stack(m, P)
        sn, sl = loo_stats(nd, YEARS, STAT_YEARS), loo_stats(ls, YEARS, STAT_YEARS)
        ix = indices(nd, ls, sn, sl)
        full = {}
        for v in VARS + ["VHI"]:
            g = np.full((len(YEARS), H * W), np.nan, np.float32)
            g[:, P] = ix[v]
            full[v] = g.reshape(len(YEARS), H, W)
        ok = np.isfinite(full["VHI"])
        if m in SEASON:
            vc = np.floor(full["VHI_clip"])
            vhi_sub[:, m - 4] = np.where(ok, vc, 255).astype(np.uint8)
        cnt = {k: cell_sums(np.zeros_like(full["VHI"]), ok & masks[k], NY, NX)[1] for k in MASKS}
        for k in MASKS:
            okm = ok & masks[k]
            sums = {v: cell_sums(full[v], okm, NY, NX)[0] for v in VARS}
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
        vv = full["VCI"][:, st["all"]]
        tr = np.array([y in STAT_YEARS for y in YEARS])
        print(f"month {m:2d}: valid VHI share of 'all' sub-pixel-years {float(ok[:, st['all']].mean()):.3f}; "
              f"VCI outside 0-100 (stat years) {float(np.mean((vv[tr] < -1e-6) | (vv[tr] > 100 + 1e-6))):.3f}; "
              f"{time.time() - t0:.0f} s", flush=True)
    rows = split[["cell_id"]].merge(pd.DataFrame([(y, m) for y in YEARS for m in SEASON if (y, m) <= (2026, 9)],
                                                 columns=["year", "month"]), how="cross")
    for k in MASKS:
        bc = pd.concat(cell_parts[k], ignore_index=True)
        bp = pd.DataFrame(prov_parts[k])
        bc.to_csv(OUT / f"base_{k}.csv.gz", index=False, float_format="%.5g")
        bp.to_csv(OUT / f"province_{k}.csv", index=False, float_format="%.6g")
        bc["t"] = bc.year * 12 + bc.month - 1
        bp["t"] = bp.year * 12 + bp.month - 1
        X = add_lags(bc.set_index(["cell_id", "t"])[VARS], bp.set_index("t")[VARS], rows)
        X = X.merge(bc[["cell_id", "year", "month", "n_all", "n_mask"]], on=["cell_id", "year", "month"], how="left")
        X = X.merge(split[["cell_id", "split"]], on="cell_id")
        X["lt20"] = X.n_all < 20
        lead = ["cell_id", "year", "month", "split", "n_all", "n_mask", "lt20"]
        X = X[lead + [c for c in X.columns if c not in lead]].sort_values(["year", "month", "cell_id"])
        assert len(X) == 112236, len(X)
        X.to_csv(OUT / f"cm_{k}.csv.gz", index=False, float_format="%.5g")
        nbr = X.split != "buffer"
        lines.append(f"cm_{k}: {len(X)} rows ({int(nbr.sum())} non-buffer); share with n_all < 20: all rows "
                     f"{X.lt20.mean():.3f}, non-buffer {X.lt20[nbr].mean():.3f}; c_VHI_clip_0 missing (non-buffer) "
                     f"{X.c_VHI_clip_0[nbr].isna().mean():.3f}; n_mask median (non-buffer) {X.n_mask[nbr].median():.0f}")
        lines.append(f"  lt20 share by month (non-buffer): "
                     f"{X[nbr].groupby('month').lt20.mean().round(3).to_dict()}")
    np.savez_compressed(OUT / "vhi_subpixel.npz", vhi=vhi_sub, years=np.array(YEARS), months=np.array(SEASON),
                        mask_all=st["all"], mask_cg=st["cg"], mask_rf=st["rf"], summer_green=sg,
                        otsu=thr, sub=SUB, note="VHI_clip floored to uint8, 255 = missing; cell = (r//20, c//20)")
    lines.append(f"run time {time.time() - t0:.0f} s")
    txt = "\n".join(lines)
    print(txt)
    (TAB / "M_features_summary.txt").write_text(txt + "\n")
    sys.exit(0)

if MODE == "bridge":
    ls = pd.read_csv(DATA / "features" / "features.csv.gz", usecols=["pid", "year", "month", "VHI"] + VARS)
    pts = pd.read_csv(DATA / "points" / "points_flags.csv", usecols=["pid", "cell_id"])
    nbc = split[split.split != "buffer"].cell_id
    trc = set(split[split.split == "train"].cell_id)
    ls = ls.merge(pts, on="pid")
    ls = ls[ls.cell_id.isin(nbc) & ls.VHI.notna()]
    lcm = ls.groupby(["cell_id", "year", "month"])[VARS].mean()
    lpm = ls.groupby(["year", "month"])[VARS].mean()
    res, lines = [], ["Bridge check (label-free): MODIS vs Landsat, 2014-2026, April-October. Landsat cell means as "
                      "s27 (pixels with a valid VHI, non-buffer cells); cells: train split only; province: "
                      "non-buffer cells. Pearson r."]
    for k in MASKS:
        X = pd.read_csv(OUT / f"cm_{k}.csv.gz")
        X = X[(X.year >= 2014)]
        for scored in (False, True):
            C = X[X.cell_id.isin(trc) & (~X.lt20 if scored else True)]
            J = C.join(lcm, on=["cell_id", "year", "month"], how="inner")
            for v in VARS:
                a = J[[f"c_{v}_0", v]].dropna()
                res.append({"mask": k, "level": "cell", "rows": "n_all>=20" if scored else "all", "var": v,
                            "month": "pooled", "n": len(a), "r": a.corr().iloc[0, 1]})
                for m, g in a.groupby(J.loc[a.index, "month"]):
                    res.append({"mask": k, "level": "cell", "rows": "n_all>=20" if scored else "all", "var": v,
                                "month": str(m), "n": len(g), "r": g.corr().iloc[0, 1]})
        P = X.groupby(["year", "month"])[[f"p_{v}_0" for v in VARS]].first().join(lpm, how="inner")
        for v in VARS:
            a = P[[f"p_{v}_0", v]].dropna()
            res.append({"mask": k, "level": "province", "rows": "all", "var": v, "month": "pooled",
                        "n": len(a), "r": a.corr().iloc[0, 1]})
    R = pd.DataFrame(res)
    R.to_csv(TAB / "M_bridge.csv", index=False, float_format="%.4f")
    sel = R[(R["var"] == "VHI_clip")]
    for k in MASKS:
        s = sel[sel["mask"] == k]
        for rows_ in ("all", "n_all>=20"):
            c = s[(s.level == "cell") & (s.rows == rows_)]
            lines.append(f"{k:3s} cell-month VHI_clip, rows {rows_:9s}: pooled r {c[c.month == 'pooled'].r.iloc[0]:.3f} "
                         f"(n {c[c.month == 'pooled'].n.iloc[0]}); by month "
                         + ", ".join(f"{m}: {r:.3f}" for m, r in zip(c.month, c.r) if m != "pooled"))
        p = s[s.level == "province"]
        lines.append(f"{k:3s} province-month VHI_clip: r {p.r.iloc[0]:.3f} (n {p.n.iloc[0]})")
    o = R[(R["mask"] == "all") & (R.month == "pooled") & (R.rows == "all")]
    lines.append("all mask, pooled r for every variable (cell | province): " + ", ".join(
        f"{v} {o[(o['var'] == v) & (o.level == 'cell')].r.iloc[0]:.3f} | {o[(o['var'] == v) & (o.level == 'province')].r.iloc[0]:.3f}"
        for v in VARS))
    # Terra overpass drift (s30 summary): growing-season mean province LST_TOA_z and TCI per year, MODIS vs Landsat
    X = pd.read_csv(OUT / "cm_all.csv.gz", usecols=["year", "month", "p_LST_TOA_z_0", "p_TCI_0", "p_NDVI_z_0"])
    pm = X.groupby(["year", "month"]).first().groupby("year").mean()
    lp = lpm.groupby("year")[["LST_TOA_z", "TCI", "NDVI_z"]].mean()
    lines.append("drift check, April-October mean of province-month values per year (MODIS | Landsat):")
    for y in pm.index:
        lines.append(f"  {y}: LST_TOA_z {pm.loc[y, 'p_LST_TOA_z_0']:+.2f} | "
                     + (f"{lp.loc[y, 'LST_TOA_z']:+.2f}" if y in lp.index else "  -  ")
                     + f"; TCI {pm.loc[y, 'p_TCI_0']:5.1f} | " + (f"{lp.loc[y, 'TCI']:5.1f}" if y in lp.index else "  -  ")
                     + f"; NDVI_z {pm.loc[y, 'p_NDVI_z_0']:+.2f} | " + (f"{lp.loc[y, 'NDVI_z']:+.2f}" if y in lp.index else "  -  "))
    J = X.groupby(["year", "month"]).first().join(lpm, how="inner")
    for a, b in [(2014, 2020), (2021, 2026)]:
        s = J[(J.index.get_level_values(0) >= a) & (J.index.get_level_values(0) <= b)]
        lines.append(f"  province-month r {a}-{b}: TCI {s.p_TCI_0.corr(s.TCI):.3f}, LST_TOA_z "
                     f"{s.p_LST_TOA_z_0.corr(s.LST_TOA_z):.3f}, NDVI_z {s.p_NDVI_z_0.corr(s.NDVI_z):.3f} (n {len(s)})")
    txt = "\n".join(lines)
    print(txt)
    (TAB / "M_bridge.txt").write_text(txt + "\n")
