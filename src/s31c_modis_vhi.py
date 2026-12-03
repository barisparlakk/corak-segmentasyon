"""Phase 3, Track A round 2: full MODIS VHI on the years with a stable Terra overpass (label-free).

Declared in docs/spec.md, "Track A round 2: full VHI on the years with a stable Terra overpass". Reads only s30's
MODIS months and static layers, cells_split.csv, test_years_long.json and s31/s31b code and masks; NO label (SPEI)
is read here, in any mode.

Stable years (view time within 10 min of the 2003-2020 mean): 2001-2021. Excluded: 2000 and 2022-2026.
LST: per sub-pixel and calendar month, mean / SD (ddof 1) / min / max from LST_STAT_YEARS = 2001-2021 minus the test
  years (2004, 2010), leaving out the row's own year when it is one of them, all LST_STAT_YEARS otherwise; at least
  MIN_YEARS = 10 years (s31.loo_stats); LST is NOT detrended.
NDVI: VCI and NDVI_z are s31b's (detrended NDVI, statistics 2000-2026 minus the test years), recomputed here with
  s31b.detrended_stats and asserted equal to s31b's stored sub-pixel VCI.
Derived (s10 / s31 formulas, s31.indices on the detrended NDVI and its statistics): TCI, LST_TOA_z, VHI = 0.5 VCI +
  0.5 TCI, VHI_clip = 0.5 clip(VCI) + 0.5 clip(TCI) (0-100). LST_TOA_z is MODIS LST (name kept for s27's columns).
Valid sub-pixel: VHI, NDVI_z and LST_TOA_z all finite; n_all = valid 'all' sub-pixels; a scored cell-month needs
  n_all >= 20. Masks all / cg / rf are s31's (from vhi_subpixel.npz).
Means, lags, pp_: as s31 / s31b (cell means over the mask's valid sub-pixels, province pools the valid sub-pixels of
  non-buffer cells, lags 0-5 over the 12 months, pp_ = mean of April-October province-month means of year - 1).
  Every month of an excluded year (2000, 2022-2026) is set missing in the cell and province tables BEFORE the lags are
  built, so any lag or pp_ value that falls in an excluded year is missing (rows in excluded years are all missing,
  n_all = 0), and the sub-pixel store holds 255 there.

Outputs (data/modis/, new names; s31/s31b files untouched):
  cmv_{all,cg,rf}.csv.gz   April-October 2000-2026 (112,236 rows each): cell_id, year, month, split, n_all, n_mask,
                           lt20, c_{var}_{0..5}, p_{var}_{0..5}, pp_{var} for var in s27's VARS
  basev_{mask}.csv.gz, provv_{mask}.csv   every month, lag 0
  vhi2_subpixel.npz        VHI_clip floored to uint8, 255 = not valid or excluded year, years x Apr-Oct x 580 x 820
  outputs/tables/M3_features_summary.txt; bridge: outputs/tables/M3_bridge.{txt,csv}

  python s31c_modis_vhi.py selftest   synthetic checks + one real-month identity with s31 (label-free)
  python s31c_modis_vhi.py run        build the features
  python s31c_modis_vhi.py bridge     MODIS round-2 vs Landsat, 2014-2021, train cells (no labels)
"""
import sys
import time
import warnings

import numpy as np
import pandas as pd

_ARGV = list(sys.argv)
sys.argv = [sys.argv[0], "lib"]
import s31_modis_features as M31  # noqa: E402
import s31b_modis_ndvi as M31B  # noqa: E402
sys.argv = _ARGV

from config import DATA, ROOT  # noqa: E402

MODE = sys.argv[1] if len(sys.argv) > 1 else "run"
OUT, MDIR, TAB = M31.OUT, M31.MDIR, ROOT / "outputs" / "tables"
SUB, MISS, MIN_YEARS = M31.SUB, M31.MISS, 10
YEARS = list(range(2000, 2027))
TEST_YEARS = M31.TEST_YEARS
STABLE = list(range(2001, 2022))
EXCLUDED = [y for y in YEARS if y not in STABLE]                 # 2000, 2022-2026
LST_STAT_YEARS = [y for y in STABLE if y not in TEST_YEARS]     # 19 years
VARS = ["VHI_clip", "VCI", "TCI", "NDVI_z", "LST_TOA_z"]        # s27's
SEASON = list(range(4, 11))
MASKS = ["all", "cg", "rf"]
LAGS = range(6)


# ---------------------------------------------------------------- core (covered by the selftest)
def lst_stats(L, years=YEARS, stat_years=LST_STAT_YEARS, min_years=MIN_YEARS):
    """s31.loo_stats on the stable statistics years only."""
    return M31.loo_stats(L, years, stat_years, min_years)


def round2_indices(nd, ls, sn, sl):
    """nd: s31b's detrended own NDVI value (sn = its detrended statistics); ls, sl: LST and its statistics.
    s31.indices with these inputs gives s31b's VCI / NDVI_z and s31's TCI / LST_TOA_z / VHI / VHI_clip."""
    return M31.indices(nd, ls, sn, sl)


def blank_excluded(base, years_col="year", excluded=EXCLUDED):
    """Set every value of an excluded year missing (before lags / pp_ are built)."""
    B = base.copy()
    ex = B[years_col].isin(excluded)
    for v in VARS:
        B.loc[ex, v] = np.nan
    for c in ("n_all", "n_mask"):
        if c in B.columns:
            B.loc[ex, c] = 0
    return B


# ---------------------------------------------------------------- selftest
def selftest():
    rng = np.random.default_rng(5)
    msg = []
    P = 200
    L = rng.normal(300, 5, (len(YEARS), P)) + rng.normal(0, 3, P)
    L[rng.random(L.shape) < 0.2] = np.nan
    # 1. leave-own-year-out on the stable statistics years equals brute force
    st, br = lst_stats(L), M31.brute_stats(L, YEARS, LST_STAT_YEARS, MIN_YEARS)
    for q in ("mean", "sd", "min", "max"):
        assert np.allclose(st[q], br[q], equal_nan=True, rtol=0, atol=1e-9), q
    msg.append("LST leave-own-year-out mean/SD/min/max on 2001-2021 minus 2004/2010 equal brute force (20% NaN)")
    # 2. excluded years (2000, 2022-2026) and test years never enter any LST statistic
    L2 = L.copy()
    for y in EXCLUDED + TEST_YEARS:
        L2[YEARS.index(y)] = rng.normal(250, 40, P)
    s2 = lst_stats(L2)
    for q in ("mean", "sd", "min", "max", "n"):
        assert np.array_equal(st[q], s2[q], equal_nan=True), q
    assert set(LST_STAT_YEARS) == set(range(2001, 2022)) - {2004, 2010} and len(LST_STAT_YEARS) == 19
    msg.append("excluded years (2000, 2022-2026) and test years, perturbed wildly, change no LST statistic of any row")
    # 3. with all years allowed it is s31's LST statistic (s31's STAT_YEARS)
    sa = lst_stats(L, stat_years=M31.STAT_YEARS)
    so = M31.loo_stats(L, YEARS, M31.STAT_YEARS, MIN_YEARS)
    assert all(np.array_equal(sa[q], so[q], equal_nan=True) for q in ("mean", "sd", "min", "max"))
    msg.append("with s31's statistics years the LST statistics are s31's exactly")
    # 4. indices: NDVI side equals s31b.ndvi_indices, VHI / clip formulas
    A = 0.3 + 0.01 * rng.normal(size=(len(YEARS), P)) + 0.003 * (np.array(YEARS)[:, None] - 2000)
    sn = M31B.detrended_stats(A, YEARS, M31B.STAT_YEARS)
    ix = round2_indices(sn["d"], L, sn, st)
    ib = M31B.ndvi_indices(sn)
    assert np.allclose(ix["VCI"], ib["VCI"], equal_nan=True) and np.allclose(ix["NDVI_z"], ib["NDVI_z"], equal_nan=True)
    with np.errstate(all="ignore"):
        tci = 100 * (st["max"] - L) / (st["max"] - st["min"])
    assert np.allclose(ix["TCI"], tci, equal_nan=True)
    assert np.allclose(ix["VHI_clip"], 0.5 * np.clip(ib["VCI"], 0, 100) + 0.5 * np.clip(tci, 0, 100), equal_nan=True)
    msg.append("VCI / NDVI_z equal s31b.ndvi_indices; TCI, VHI_clip follow s10/s31 (clip each part to 0-100)")
    # 5. excluded-year blanking: lags and pp_ into 2000 / 2022 are missing
    t_all = np.arange(12 * 2000, 12 * 2027)
    bc = pd.DataFrame({"cell_id": 7, "t": t_all, "year": t_all // 12, **{v: 1.0 for v in VARS}})
    bp = pd.DataFrame({"t": t_all, "year": t_all // 12, **{v: 2.0 for v in VARS}})
    bc, bp = blank_excluded(bc), blank_excluded(bp)
    rows = pd.DataFrame({"cell_id": 7, "year": [2001, 2001, 2002, 2021, 2022], "month": [4, 8, 4, 10, 4]})
    X = M31B.add_lags(bc.set_index(["cell_id", "t"])[VARS], bp.set_index("t")[VARS], rows, VARS)
    assert np.isnan(X.c_TCI_4[0]) and np.isnan(X.p_VHI_clip_5[0]) and np.isfinite(X.c_TCI_3[0])   # Dec/Nov 2000
    assert np.isnan(X.pp_TCI[0]) and np.isnan(X.pp_TCI[1]) and X.pp_TCI[2] == 2.0                  # 2001 <- 2000
    assert np.isfinite(X.c_VCI_0[3]) and X.pp_VCI[3] == 2.0
    r22 = X.loc[4]                                                                                # April 2022
    assert all(np.isnan(r22[f"{p}_{v}_{l}"]) for p in "cp" for v in VARS for l in range(4))       # Apr-Jan 2022
    assert all(np.isfinite(r22[f"{p}_{v}_{l}"]) for p in "cp" for v in VARS for l in (4, 5))      # Dec/Nov 2021
    msg.append("lags / pp_ that fall in 2000 or 2022+ are missing (April 2001 lags 4-5, pp_ 2001; April 2022 lags "
               "0-3); values in 2001-2021 kept")
    # 6. real month (July, label-free): with s31's statistics years and s31's validity, TCI and LST_TOA_z cell means
    #    reproduce s31's base_all
    st_ = M31.load_static()
    Pi = np.flatnonzero(st_["all"].ravel())
    nd, ls = M31.month_stack(7, Pi)
    s_n, s_l = M31.loo_stats(nd, YEARS, M31.STAT_YEARS), lst_stats(ls, stat_years=M31.STAT_YEARS)
    ix = M31.indices(nd, ls, s_n, s_l)
    ok = np.zeros((len(YEARS), M31.H * M31.W), bool)
    ok[:, Pi] = np.isfinite(ix["VHI"])
    ok = ok.reshape(len(YEARS), M31.H, M31.W) & st_["all"]
    base = pd.read_csv(OUT / "base_all.csv.gz")
    base = base[base.month == 7].set_index(["year", "cell_id"])
    worst = 0.0
    for v in ("TCI", "LST_TOA_z"):
        g = np.full((len(YEARS), M31.H * M31.W), np.nan)
        g[:, Pi] = ix[v]
        s, n = M31.cell_sums(np.nan_to_num(g.reshape(len(YEARS), M31.H, M31.W)), ok, M31.NY, M31.NX)
        with np.errstate(all="ignore"):
            mean = (s / n)[:, M31.split.iy, M31.split.ix]
        ref = np.stack([base.loc[y].reindex(M31.split.cell_id)[v].values for y in YEARS])
        good = np.isfinite(ref)
        assert np.array_equal(good, np.isfinite(mean))
        worst = max(worst, float(np.max(np.abs(mean[good] - ref[good]) / np.maximum(np.abs(ref[good]), 1))))
    assert worst < 1e-4, worst
    msg.append(f"real July (label-free): with s31's statistics years, TCI and LST_TOA_z cell means equal s31's "
               f"base_all (max relative difference {worst:.1e}, s31 stored 5 significant digits)")
    for m in msg:
        print("PASS:", m)
    print("selftest: all checks PASSED")


# ---------------------------------------------------------------- run
def run():
    t0 = time.time()
    split = M31.split
    NY, NX, H, W = M31.NY, M31.NX, M31.H, M31.W
    old = np.load(OUT / "vhi_subpixel.npz")
    old_v = np.load(OUT / "vci_subpixel.npz")
    masks = {k: old[f"mask_{k}"] for k in MASKS}
    P = np.flatnonzero(masks["all"].ravel())
    nb = np.zeros((NY, NX), bool)
    nbs = split[split.split != "buffer"]
    nb[nbs.iy, nbs.ix] = True
    vhi_sub = np.full((len(YEARS), len(SEASON), H, W), 255, np.uint8)
    cell_parts = {k: [] for k in MASKS}
    prov_parts = {k: [] for k in MASKS}
    ex = np.array([y in EXCLUDED for y in YEARS])
    stat_rows = []
    for m in range(1, 13):
        nd, ls = M31.month_stack(m, P)
        sn = M31B.detrended_stats(nd, YEARS, M31B.STAT_YEARS)
        sl = lst_stats(ls)
        ix = round2_indices(sn["d"], ls, sn, sl)
        valid = np.isfinite(ix["VHI"]) & np.isfinite(ix["NDVI_z"]) & np.isfinite(ix["LST_TOA_z"])
        valid[ex] = False
        if m in SEASON:                                   # NDVI side must be s31b's exactly
            vb = np.full((len(YEARS), H * W), 255, np.uint8)
            vb[:, P] = M31B.vci_uint8(np.where(np.isfinite(ix["VCI"]) & np.isfinite(ix["NDVI_z"]), ix["VCI"], np.nan))
            assert np.array_equal(vb.reshape(len(YEARS), H, W), old_v["vci"][:, m - 4]), f"VCI differs from s31b, month {m}"
            g = np.full((len(YEARS), H * W), 255, np.uint8)
            vc = np.floor(np.nan_to_num(ix["VHI_clip"]))
            g[:, P] = np.where(valid, vc, 255).astype(np.uint8)
            vhi_sub[:, m - 4] = g.reshape(len(YEARS), H, W)
        full = {}
        for v in VARS:
            g = np.full((len(YEARS), H * W), np.nan)
            g[:, P] = np.where(valid, ix[v], np.nan)
            full[v] = g.reshape(len(YEARS), H, W)
        ok = np.zeros((len(YEARS), H * W), bool)
        ok[:, P] = valid
        ok = ok.reshape(len(YEARS), H, W)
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
        tr = np.array([y in LST_STAT_YEARS for y in YEARS])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            stat_rows.append({"month": m, "valid_share_stable_stat_years": float(valid[tr].mean()),
                              "TCI_outside_0_100": float(np.mean((ix["TCI"][tr] < -1e-6) | (ix["TCI"][tr] > 100 + 1e-6))),
                              "mean_TCI_stat_years": float(np.nanmean(ix["TCI"][tr])),
                              "mean_VHI_clip_stat_years": float(np.nanmean(ix["VHI_clip"][tr]))})
        print(f"month {m:2d}: valid share (stable statistics years) {valid[tr].mean():.3f}; {time.time() - t0:.0f} s",
              flush=True)
    rows = split[["cell_id"]].merge(pd.DataFrame([(y, m) for y in YEARS for m in SEASON if (y, m) <= (2026, 9)],
                                                 columns=["year", "month"]), how="cross")
    lines = [f"s31c (Track A round 2, full VHI on stable-overpass years; docs/spec.md). LST statistics years "
             f"({len(LST_STAT_YEARS)}): {LST_STAT_YEARS[0]}-{LST_STAT_YEARS[-1]} minus {TEST_YEARS}, leave-own-year-out, "
             f"MIN_YEARS {MIN_YEARS}, not detrended; VCI / NDVI_z = s31b (asserted equal to vci_subpixel.npz); "
             f"excluded years {EXCLUDED} set missing before lags",
             "masks (s31's): " + ", ".join(f"{k} {int(v.sum())}" for k, v in masks.items())]
    for k in MASKS:
        bc = blank_excluded(pd.concat(cell_parts[k], ignore_index=True))
        bp = blank_excluded(pd.DataFrame(prov_parts[k]))
        bc.to_csv(OUT / f"basev_{k}.csv.gz", index=False, float_format="%.6g")
        bp.to_csv(OUT / f"provv_{k}.csv", index=False, float_format="%.7g")
        bc["t"] = bc.year * 12 + bc.month - 1
        bp["t"] = bp.year * 12 + bp.month - 1
        X = M31B.add_lags(bc.set_index(["cell_id", "t"])[VARS], bp.set_index("t")[VARS], rows, VARS)
        X = X.merge(bc[["cell_id", "year", "month", "n_all", "n_mask"]], on=["cell_id", "year", "month"], how="left")
        X = X.merge(split[["cell_id", "split"]], on="cell_id")
        X["lt20"] = X.n_all < 20
        lead = ["cell_id", "year", "month", "split", "n_all", "n_mask", "lt20"]
        X = X[lead + [c for c in X.columns if c not in lead]].sort_values(["year", "month", "cell_id"])
        assert len(X) == 112236, len(X)
        assert X.loc[X.year.isin(EXCLUDED), [f"{p}_{v}_0" for p in "cp" for v in VARS]].isna().all().all()
        assert (X.loc[X.year.isin(EXCLUDED), "n_all"] == 0).all()
        X.to_csv(OUT / f"cmv_{k}.csv.gz", index=False, float_format="%.6g")
        st_rows = (X.split == "train") & X.year.isin([y for y in STABLE if y not in TEST_YEARS])
        nbr = (X.split != "buffer") & X.year.isin(STABLE)
        lines.append(f"cmv_{k}: {len(X)} rows; stable years, non-buffer: n_all < 20 share {X.lt20[nbr].mean():.3f}, "
                     f"c_VHI_clip_0 missing {X.c_VHI_clip_0[nbr].isna().mean():.3f}; train cells x 19 training years "
                     f"with n_all >= 20: {int((st_rows & ~X.lt20).sum())}; any lag/pp missing among those: "
                     f"{X.loc[st_rows & ~X.lt20, [c for c in X.columns if c.startswith(('c_', 'p_', 'pp_'))]].isna().any(axis=1).mean():.3f}")
        if k == "all":
            pm = X[X.year.isin(STABLE)].groupby(["year", "month"]).first().groupby("year")[
                ["p_VHI_clip_0", "p_TCI_0", "p_LST_TOA_z_0", "p_VCI_0", "p_NDVI_z_0"]].mean()
            o = pd.read_csv(OUT / "cm_all.csv.gz", usecols=["year", "month", "p_TCI_0", "p_VHI_clip_0"])
            o = o.groupby(["year", "month"]).first().groupby("year").mean()
            lines.append("  per year, April-October mean of province-month values: VHI_clip, TCI, LST_TOA_z, VCI, "
                         "NDVI_z (s31c) | s31's TCI, VHI_clip (drifted statistics)")
            for y in pm.index:
                r = pm.loc[y]
                lines.append(f"    {y}: VHI_clip {r.p_VHI_clip_0:5.1f}  TCI {r.p_TCI_0:5.1f}  LST_z {r.p_LST_TOA_z_0:+.2f}  "
                             f"VCI {r.p_VCI_0:5.1f}  NDVI_z {r.p_NDVI_z_0:+.2f} | s31 TCI {o.loc[y, 'p_TCI_0']:5.1f}, "
                             f"VHI_clip {o.loc[y, 'p_VHI_clip_0']:5.1f}")
    np.savez_compressed(OUT / "vhi2_subpixel.npz", vhi=vhi_sub, years=np.array(YEARS), months=np.array(SEASON),
                        mask_all=masks["all"], mask_cg=masks["cg"], mask_rf=masks["rf"], sub=SUB,
                        note="s31c VHI_clip (s31b detrended VCI, stable-year LST statistics) floored to uint8; 255 = "
                             "not valid or excluded year (2000, 2022-2026); cell = (r//20, c//20)")
    lines.append("per calendar month (sub-pixels of 'all', LST statistics years):")
    lines.append(pd.DataFrame(stat_rows).round(3).to_string(index=False))
    lines.append(f"run time {time.time() - t0:.0f} s")
    txt = "\n".join(lines)
    print(txt)
    (TAB / "M3_features_summary.txt").write_text(txt + "\n")


def bridge():
    split = M31.split
    ls = pd.read_csv(DATA / "features" / "features.csv.gz", usecols=["pid", "year", "month", "VHI"] + VARS)
    pts = pd.read_csv(DATA / "points" / "points_flags.csv", usecols=["pid", "cell_id"])
    nbc = split[split.split != "buffer"].cell_id
    trc = set(split[split.split == "train"].cell_id)
    ls = ls.merge(pts, on="pid")
    ls = ls[ls.cell_id.isin(nbc) & ls.VHI.notna() & (ls.year <= 2021)]
    lcm = ls.groupby(["cell_id", "year", "month"])[VARS].mean()
    lpm = ls.groupby(["year", "month"])[VARS].mean()
    res = []
    for k in MASKS:
        X = pd.read_csv(OUT / f"cmv_{k}.csv.gz")
        X = X[(X.year >= 2014) & (X.year <= 2021)]
        O = pd.read_csv(OUT / f"cm_{k}.csv.gz", usecols=["cell_id", "year", "month"] + [f"{p}_{v}_0" for p in "cp" for v in VARS])
        O = O[(O.year >= 2014) & (O.year <= 2021)].set_index(["cell_id", "year", "month"]).add_suffix("_s31")
        X = X.join(O, on=["cell_id", "year", "month"])
        for scored in (False, True):
            C = X[X.cell_id.isin(trc) & (~X.lt20 if scored else True)]
            J = C.join(lcm, on=["cell_id", "year", "month"], how="inner")
            for v in VARS:
                for src, col in (("s31c", f"c_{v}_0"), ("s31", f"c_{v}_0_s31")):
                    a = J[[col, v]].dropna()
                    tag = dict(mask=k, level="cell", rows="n_all>=20" if scored else "all", var=v, modis=src)
                    res.append({**tag, "month": "pooled", "n": len(a), "r": a.corr().iloc[0, 1]})
                    for m, g in a.groupby(J.loc[a.index, "month"]):
                        res.append({**tag, "month": str(m), "n": len(g), "r": g.corr().iloc[0, 1]})
        Pm = X.groupby(["year", "month"])[[f"p_{v}_0" for v in VARS] + [f"p_{v}_0_s31" for v in VARS]].first().join(lpm, how="inner")
        for v in VARS:
            for src, col in (("s31c", f"p_{v}_0"), ("s31", f"p_{v}_0_s31")):
                a = Pm[[col, v]].dropna()
                res.append(dict(mask=k, level="province", rows="all", var=v, modis=src, month="pooled", n=len(a),
                                r=a.corr().iloc[0, 1]))
    R = pd.DataFrame(res)
    R.to_csv(TAB / "M3_bridge.csv", index=False, float_format="%.4f")
    g = lambda **q: R.loc[np.logical_and.reduce([R[a] == b for a, b in q.items()])]
    L = ["Bridge check M3 (label-free): MODIS round 2 (s31c: s31b detrended VCI/NDVI_z, LST statistics from the stable "
         "years) vs Landsat, 2014-2021 (stable years only), April-October. Landsat cell means as s27; cells: train "
         "split; province: non-buffer cells. Pearson r; '(s31 ...)' = s31's drifted-statistics MODIS on the same years."]
    for k in MASKS:
        for v in VARS:
            c = g(mask=k, level="cell", rows="all", var=v, modis="s31c")
            c0 = g(mask=k, level="cell", rows="all", var=v, modis="s31")
            p = g(mask=k, level="province", var=v, modis="s31c")
            p0 = g(mask=k, level="province", var=v, modis="s31")
            pc = lambda d: d[d.month == "pooled"].r.iloc[0]
            L.append(f"{k:3s} {v:9s}: cell r {pc(c):.3f} (s31 {pc(c0):.3f}; n {c[c.month == 'pooled'].n.iloc[0]}) | "
                     f"province-month r {pc(p):.3f} (s31 {pc(p0):.3f}; n {p.n.iloc[0]}); cell by month "
                     + ", ".join(f"{m}: {r:.2f}" for m, r in zip(c.month, c.r) if m != "pooled"))
    txt = "\n".join(L)
    print(txt)
    (TAB / "M3_bridge.txt").write_text(txt + "\n")


if __name__ == "__main__":
    if MODE == "selftest":
        selftest()
    elif MODE == "run":
        run()
    elif MODE == "bridge":
        bridge()
    else:
        sys.exit("usage: python s31c_modis_vhi.py selftest | run | bridge")
