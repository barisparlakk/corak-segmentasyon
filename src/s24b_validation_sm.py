"""Phase 2, V2 and V3: VHI and SPEI-3 against ERA5-Land soil moisture; was 2022 a carry-over year?

Declared in docs/spec.md: "Phase 2" (V2, V3), its addendum (layers 3-4, amended V3 reading) and
"V2 and V3 mechanics fixed on Tue 1 Dec, before any soil-moisture comparison".
Inputs: data/climate/soil_moisture_monthly.nc (s23_soil_moisture.py), spei3.nc, s13_eval.load_rows().

Usage: python s24b_validation_sm.py selftest  -> synthetic checks only
       python s24b_validation_sm.py           -> runs V2 and V3 once

Outputs: outputs/tables/validation_V2.csv/.txt, validation_V3.csv/.txt
"""
import sys

import numpy as np
import pandas as pd
import xarray as xr

from config import CLIMATE_DIR, REF_END, REF_START, ROOT
from s03_spei import glo_spei

TAB = ROOT / "outputs" / "tables"
N_BOOT, SEED = 2000, 0
LAYERS = ["sm_root", "sm1", "sm2", "sm3", "sm4"]


def sm_z(da):
    """z per cell and calendar month against REF_START-REF_END (ddof 1)."""
    ref = da.sel(time=slice(str(REF_START), str(REF_END))).groupby("time.month")
    mu, sd = ref.mean("time"), ref.std("time", ddof=1)
    return ((da.groupby("time.month") - mu).groupby("time.month") / sd).drop_vars("month")


def r(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 2 and x[ok].std() > 0 and y[ok].std() > 0 else np.nan


def boot(by_year, fn):
    """by_year: {year: array}; fn(stacked array) -> float. Year-block percentile bootstrap."""
    years = sorted(by_year)
    rng = np.random.default_rng(SEED)
    d = np.array([fn(np.vstack([by_year[y] for y in rng.choice(years, len(years))])) for _ in range(N_BOOT)])
    d = d[~np.isnan(d)]
    return np.quantile(d, 0.025), np.quantile(d, 0.975), N_BOOT - len(d)


def v2_stats(cmv, col):
    """Comparisons 1-3 for one soil-moisture column on the s14 rows (VHI, spei3 and col present)."""
    out = {"layer": col}
    a = cmv[["year", "VHI", "spei3", col]].to_numpy()
    by = {y: a[a[:, 0] == y][:, 1:] for y in np.unique(a[:, 0])}
    out["r_cellmonth"] = r(cmv.VHI, cmv[col])
    out["r_cellmonth_lo"], out["r_cellmonth_hi"], _ = boot(by, lambda m: r(m[:, 0], m[:, 2]))
    yr = cmv.groupby("year")[["VHI", "spei3", col]].mean()
    out["r_season_years"] = r(yr.VHI, yr[col])
    out["r_season_spei3"] = r(yr.VHI, yr.spei3)
    byy = {y: yr.loc[[y]].to_numpy() for y in yr.index}
    out["r_season_years_lo"], out["r_season_years_hi"], _ = boot(byy, lambda m: r(m[:, 0], m[:, 2]))
    dm = cmv[["year", "VHI", "spei3", col]].copy()
    for c in ["VHI", "spei3", col]:
        dm[c] = dm[c] - cmv.groupby(["year", "month"])[c].transform("mean")
    out["r_within_vhi_sm"] = r(dm.VHI, dm[col])
    out["r_within_spei3_sm"] = r(dm.spei3, dm[col])
    out["r_within_vhi_spei3"] = r(dm.VHI, dm.spei3)
    d = dm.to_numpy()
    byd = {y: d[d[:, 0] == y][:, 1:] for y in np.unique(d[:, 0])}
    out["r_within_vhi_sm_lo"], out["r_within_vhi_sm_hi"], _ = boot(byd, lambda m: r(m[:, 0], m[:, 2]))
    out["r_within_spei3_sm_lo"], out["r_within_spei3_sm_hi"], _ = boot(byd, lambda m: r(m[:, 1], m[:, 2]))
    v, s = out["r_within_vhi_sm"], out["r_within_spei3_sm"]
    out["reading_3"] = ("label is the limit" if v >= 0.20 and s < 0.20 else
                        "inconclusive" if v < 0.20 and s < 0.20 else "neither declared reading")
    return out


def province_mean(arr, cells):
    """arr (time, lat, lon) -> frac_in-weighted mean over cells touching the province, per time step."""
    v = arr[:, cells.iy.values, cells.ix.values]
    w = cells.frac_in.values
    return (v * w).sum(axis=1) / w.sum()


def v3_reading(row):
    deep_dry = row["sm3"] < -0.5 or row["sm4"] < -0.5
    if deep_dry and row["spei12"] < -0.5 and row["spei3"] >= -0.5:
        return "supported"
    if all(row[f"sm{i}"] >= 0 for i in range(1, 5)):
        return "not supported"
    return "inconclusive"


# ---------------------------------------------------------------- self-test
def selftest():
    rng = np.random.default_rng(3)
    t = pd.date_range("1991-01-01", "2026-09-01", freq="MS")
    da = xr.DataArray(rng.normal(5, 2, (len(t), 2, 2)) + np.arange(len(t))[:, None, None] % 12,
                      dims=("time", "lat", "lon"), coords={"time": t, "lat": [1, 2], "lon": [1, 2]})
    z = sm_z(da).sel(time=slice("1991", "2020"))
    g = z.groupby("time.month")
    assert float(abs(g.mean("time")).max()) < 1e-9 and float(abs(g.std("time", ddof=1) - 1).max()) < 1e-9
    # province mean weighting
    cells = pd.DataFrame({"iy": [0, 1], "ix": [0, 0], "frac_in": [1.0, 0.0]})
    arr = np.arange(8, dtype=float).reshape(2, 2, 2)
    assert np.allclose(province_mean(arr, cells), arr[:, 0, 0])
    # within-month r unchanged by adding year-month constants; identical columns give r = 1
    n = 3000
    df = pd.DataFrame({"year": rng.integers(2014, 2021, n), "month": rng.integers(4, 11, n),
                       "VHI": rng.normal(size=n)})
    df["spei3"] = rng.normal(size=n)
    df["sm"] = df.VHI + 0.0
    shift = df.groupby(["year", "month"]).ngroup() * 10.0
    o1 = v2_stats(df, "sm")
    df["sm"] = df.sm + shift
    o2 = v2_stats(df, "sm")
    assert abs(o1["r_within_vhi_sm"] - 1) < 1e-9 and abs(o2["r_within_vhi_sm"] - 1) < 1e-9
    assert o2["reading_3"] == "label is the limit"
    # V3 reading rules
    base = {"sm1": 0.1, "sm2": 0.1, "sm3": -0.6, "sm4": 0.2, "spei12": -0.7, "spei3": 0.0}
    assert v3_reading(base) == "supported"
    assert v3_reading({**base, "sm3": 0.1}) == "not supported"
    assert v3_reading({**base, "spei12": 0.0}) == "inconclusive"
    print("selftest passed")


# ---------------------------------------------------------------- the one real run
def main():
    from s13_eval import load_rows
    sm = xr.open_dataset(CLIMATE_DIR / "soil_moisture_monthly.nc")
    sp = xr.open_dataset(CLIMATE_DIR / "spei3.nc")
    cells = pd.read_csv(CLIMATE_DIR / "cells_split.csv")
    t = sm.time.to_index()
    Z = {c: sm_z(sm[c]).values for c in LAYERS}

    # ---- V2 rows: exactly s14's
    rows = load_rows()
    long = pd.DataFrame({"cell_id": np.tile(cells.cell_id.values, len(t)), "year": np.repeat(t.year, len(cells)),
                         "month": np.repeat(t.month, len(cells))})
    for c in LAYERS:
        long[c] = Z[c][:, cells.iy, cells.ix].ravel()
    res, test = [], []
    for setname in ["train", "temporal test"]:
        a = rows[rows.set == setname]
        cmv = a.groupby(["cell_id", "year", "month"]).agg(VHI=("VHI_clip", "mean"),
                                                          spei3=("spei3", "first")).reset_index()
        cmv = cmv.merge(long, on=["cell_id", "year", "month"], how="left")
        assert cmv[LAYERS].notna().all().all()
        if setname == "train":
            assert len(cmv) == 33874 and abs(r(cmv.VHI, cmv.spei3) - 0.526) < 5e-4, (len(cmv), r(cmv.VHI, cmv.spei3))
            res = [v2_stats(cmv, c) for c in LAYERS]
            r_spei_cm = r(cmv.VHI, cmv.spei3)
        else:
            for c in LAYERS:
                test.append({"layer": c, "r_cellmonth_test": r(cmv.VHI, cmv[c]), "r_vhi_spei3_test": r(cmv.VHI, cmv.spei3)})
            test_seasons = cmv.groupby("year")[["VHI", "spei3"] + LAYERS].mean()
    v2 = pd.DataFrame(res).merge(pd.DataFrame(test), on="layer")
    TAB.mkdir(parents=True, exist_ok=True)
    v2.to_csv(TAB / "validation_V2.csv", index=False)
    ci = lambda r_, k: f"{r_[k]:+.3f} [{r_[k + '_lo']:+.3f}, {r_[k + '_hi']:+.3f}]"
    L = ["V2: VHI against ERA5-Land soil moisture z (training years x training cells, n = 33,874 cell-months;",
         "    95% year-block bootstrap, 2000 draws, seed 0). Primary layer: sm_root (0-28 cm).", "",
         f"reference: r(VHI, SPEI-3) cell-month = {r_spei_cm:.3f}; season means = {v2.r_season_spei3.iloc[0]:.3f}; "
         f"within-month = {v2.r_within_vhi_spei3.iloc[0]:.3f}", ""]
    for _, x in v2.iterrows():
        L += [f"{x.layer}",
              f"  1. cell-month r(VHI, SM z)        {ci(x, 'r_cellmonth')}",
              f"  2. season means r (11 years)      {ci(x, 'r_season_years')}",
              f"  3. within-month r(VHI, SM z)      {ci(x, 'r_within_vhi_sm')}",
              f"     within-month r(SPEI-3, SM z)   {ci(x, 'r_within_spei3_sm')}",
              f"     declared reading of 3: {x.reading_3}",
              f"  test years (2021-22, training cells), cell-month r(VHI, SM z) {x.r_cellmonth_test:+.3f} "
              f"(r(VHI, SPEI-3) there {x.r_vhi_spei3_test:+.3f})", ""]
    L += ["test-year season means (training cells):", test_seasons.round(2).to_string()]
    (TAB / "validation_V2.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # ---- V3: province means
    allc = pd.read_csv(CLIMATE_DIR / "cells.csv")
    allc = allc[allc.frac_in > 0]
    assert len(allc) == 597
    prov = pd.DataFrame({"time": t})
    for c in LAYERS:
        prov[c] = province_mean(Z[c], allc)
    prov["spei3"] = province_mean(sp.spei3.values, allc)
    for k in (6, 12):
        acc = sp.D.rolling(time=k).sum().values
        prov[f"spei{k}"] = province_mean(glo_spei(acc, t.month.values, t.year.values), allc)
    prov["year"], prov["month"] = prov.time.dt.year, prov.time.dt.month
    test_years = [2021, 2022]
    train_years = [y for y in range(2014, 2027) if y not in test_years]
    cols = LAYERS + ["spei3", "spei6", "spei12"]
    mam = prov[prov.month.between(3, 8)]
    tr = mam[mam.year.isin(train_years)].groupby("month")[cols]
    ctx = pd.concat({"2021": mam[mam.year == 2021].set_index("month")[cols],
                     "2022": mam[mam.year == 2022].set_index("month")[cols],
                     "train min": tr.min(), "train median": tr.median(), "train max": tr.max()}, axis=1)
    ctx.to_csv(TAB / "validation_V3.csv")
    amj = prov[(prov.year == 2022) & prov.month.between(4, 6)][cols].mean()
    amj21 = prov[(prov.year == 2021) & prov.month.between(4, 6)][cols].mean()
    L = ["V3: was 2022 a carry-over year? Province means (frac_in-weighted, 597 cells). SM as z vs 1991-2020.", "",
         "April-June mean of the monthly province means:",
         pd.DataFrame({"2022": amj, "2021": amj21}).round(2).T.to_string(), "",
         f"declared reading (April-June 2022): {v3_reading(amj)}", "",
         "March-August, month by month (2022, 2021, training-year min / median / max):"]
    for c in cols:
        L.append(f"\n{c}\n" + ctx.xs(c, axis=1, level=1).round(2).T.to_string())
    (TAB / "validation_V3.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    selftest()
    if not (len(sys.argv) > 1 and sys.argv[1] == "selftest"):
        main()
