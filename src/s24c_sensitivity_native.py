"""Sensitivity check: the main results with SPEI-3 labels built from native-resolution temperatures.

Declared in docs/spec.md, "Sensitivity check with native-resolution temperatures" (Tue 1 Dec). The current
labels stay the record; nothing here replaces a declared result. Each block first reproduces the current
number with the current labels (assert), then recomputes it with the native labels.

Inputs: data/climate/check_temperature_native.nc (s02b_temperature_check.py), climate_monthly.nc, spei3.nc,
        soil_moisture_monthly.nc, the V1 inputs from s23.
Outputs: data/climate/labels_native_cell_month.csv, outputs/tables/sensitivity_native_labels.txt
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from config import CLIMATE_DIR, DATA, ROOT, SPEI_CUTS
from s03_spei import glo_spei, ra_mm_per_day
from s13_eval import load_rows, majority, score_table
import s24_validation as v1
import s24b_validation_sm as v2

TAB = ROOT / "outputs" / "tables"
CLASS_NAMES = ["severe", "moderate", "mild", "none"]
L = ["Sensitivity check: SPEI-3 from native-resolution ERA5-Land temperatures ('native') vs the current labels",
     "('current'). The current labels remain the record.", ""]

# ---- 0. native SPEI-3 (exactly s03) and its label file
c = xr.open_dataset(CLIMATE_DIR / "climate_monthly.nc")
nt = xr.open_dataset(CLIMATE_DIR / "check_temperature_native.nc")
time = c.time.to_index()
lat2d = np.broadcast_to(c.lat.values[:, None], (c.sizes["lat"], c.sizes["lon"]))
ra = ra_mm_per_day(lat2d[None], (time + np.timedelta64(14, "D")).day_of_year.values[:, None, None])
pet = np.clip(0.0023 * ra * (nt.Tmean.values + 17.8) * np.sqrt(np.clip(nt.Tmax.values - nt.Tmin.values, 0, None))
              * time.days_in_month.values[:, None, None], 0, None)
D = c.P.values - pet
acc = pd.DataFrame(D.reshape(len(time), -1)).rolling(3).sum().to_numpy().reshape(D.shape)
S_native = glo_spei(acc, time.month.values, time.year.values)

lab = pd.read_csv(CLIMATE_DIR / "labels_cell_month.csv")
cells = pd.read_csv(CLIMATE_DIR / "cells.csv")
lab = lab.merge(cells[["cell_id", "iy", "ix"]], on="cell_id")
ti = pd.Index(time).get_indexer(pd.to_datetime(dict(year=lab.year, month=lab.month, day=1)))
nat = lab[["cell_id", "year", "month", "split"]].copy()
nat["native"] = S_native[ti, lab.iy, lab.ix]
nat["cls"] = np.digitize(nat.native, SPEI_CUTS)
nat.to_csv(CLIMATE_DIR / "labels_native_cell_month.csv", index=False)
L.append(f"labels: {len(nat)} cell-months; class agreement with current {(nat.cls.values == lab.cls.values).mean():.1%}")
L.append("")

# ---- 1. VHI baseline scores
L.append("1. VHI baseline (s14 method), macro F1 [95% CI] and QWK")
sc = {}
for target, name in [("spei3", "current"), ("native", "native")]:
    rows = load_rows(target)
    rows["vhi_kogan"] = np.digitize(rows.VHI_clip, [20, 30, 40])
    rows["always_none"] = 3
    sc[name] = pd.concat([score_table(majority(rows, "always_none"), "always none"),
                          score_table(majority(rows, "vhi_kogan"), "VHI Kogan")])
    if name == "current":
        ref = pd.read_csv(TAB / "baseline_scores.csv")
        chk = ref.merge(sc[name], on=["method", "set"], suffixes=("", "_new"))
        assert len(chk) == 8 and np.allclose(chk.macro_F1, chk.macro_F1_new), "baseline not reproduced"
        rows_cur = rows
    else:
        rows_nat = rows
m = sc["current"].merge(sc["native"], on=["method", "set"], suffixes=("_cur", "_nat"))
for _, r in m.iterrows():
    L.append(f"  {r.method:<12} {r.set:<14} current {r.macro_F1_cur:.3f} [{r.F1_lo_cur:.3f}, {r.F1_hi_cur:.3f}] QWK "
             f"{r.QWK_cur:+.3f} | native {r.macro_F1_nat:.3f} [{r.F1_lo_nat:.3f}, {r.F1_hi_nat:.3f}] QWK {r.QWK_nat:+.3f}"
             f"  (n {r.n_cell_months_cur} / {r.n_cell_months_nat})")
L.append("")


# ---- 2. VHI-SPEI-3 agreement on the s14 training rows
def agreement(rows):
    a = rows[rows.set == "train"]
    cmv = a.groupby(["cell_id", "year", "month"]).agg(VHI=("VHI_clip", "mean"), spei3=("spei3", "first")).reset_index()
    yr = cmv.groupby("year")[["VHI", "spei3"]].mean()
    dv = cmv.VHI - cmv.groupby(["year", "month"]).VHI.transform("mean")
    ds = cmv.spei3 - cmv.groupby(["year", "month"]).spei3.transform("mean")
    return cmv, cmv.VHI.corr(cmv.spei3), yr.VHI.corr(yr.spei3), dv.corr(ds)


cmv_cur, *ag_cur = agreement(rows_cur)
cmv_nat, *ag_nat = agreement(rows_nat)
assert abs(ag_cur[0] - 0.526) < 5e-4 and abs(ag_cur[1] - 0.858) < 5e-4 and abs(ag_cur[2] - 0.010) < 5e-4, ag_cur
L.append("2. VHI vs SPEI-3, training years x training cells (s14)")
for k, a, b in zip(["cell-month r", "season means r", "within-month r"], ag_cur, ag_nat):
    L.append(f"  {k:<16} current {a:+.3f} | native {b:+.3f}")
L.append("")

# ---- 3. V1 primary row with the district SPEI-3 rebuilt from the native labels
dist = gpd.read_file(DATA / "validation" / "districts.geojson").to_crs(32637)
pts = pd.read_csv(DATA / "points" / "points_flags.csv")
gp = gpd.sjoin(gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.x, pts.y), crs=32637),
               dist[["district", "geometry"]], how="left", predicate="within")
pts["district"] = gp.district.values
pts = pts[(pts.lc == 40) & ~pts.irrigated_proxy & pts.district.notna()]
f = pd.read_csv(DATA / "features" / "features.csv.gz", usecols=["pid", "year", "month", "VHI_clip"])
f = f[f.month.isin([4, 5, 6])].merge(pts[["pid", "cell_id", "district"]], on="pid")
f = f.merge(lab[["cell_id", "year", "month", "spei3"]], on=["cell_id", "year", "month"], how="left")
f = f.merge(nat[["cell_id", "year", "month", "native"]], on=["cell_id", "year", "month"], how="left")
pm = f.groupby(["district", "year", "pid"]).agg(n=("VHI_clip", "count"), vhi=("VHI_clip", "mean"),
                                                 spei3=("spei3", "mean"), native=("native", "mean")).reset_index()
pm = pm[pm.n >= 2]
d = pm.groupby(["district", "year"]).agg(n_points=("pid", "size"), vhi=("vhi", "mean"), spei3=("spei3", "mean"),
                                         native=("native", "mean")).reset_index()
d.loc[d.n_points < 20, ["vhi", "spei3", "native"]] = np.nan
pred = pd.read_csv(DATA / "validation" / "district_predictors.csv")
ref = pred[pred.window == "AprJun"].merge(d, on=["district", "year"], suffixes=("", "_re")).dropna(subset=["spei3"])
assert np.allclose(ref.spei3, ref.spei3_re) and np.allclose(ref.vhi, ref.vhi_re), "district predictors not reproduced"
yields = pd.read_csv(DATA / "validation" / "yields_district.csv")
p_cur = pred.copy()
p_nat = pred.copy()
nat_map = d.set_index(["district", "year"]).native
sel = p_nat.window == "AprJun"
p_nat.loc[sel, "spei3"] = [nat_map.get((a, b), np.nan) for a, b in zip(p_nat[sel].district, p_nat[sel].year)]
r_cur, _ = v1.analyse(yields, p_cur, "wheat", "dry", "AprJun")
r_nat, _ = v1.analyse(yields, p_nat, "wheat", "dry", "AprJun")
assert abs(r_cur["r_vhi"] - 0.47) < 0.005 and abs(r_cur["r_spei"] - 0.50) < 0.005, r_cur
L.append("3. V1 primary (dry wheat, April-June), Pearson r [95% year-block CI]")
for k in ["r_vhi", "r_spei", "diff_vhi_minus_spei", "partial_vhi_given_spei"]:
    L.append(f"  {k:<24} current {r_cur[k]:+.2f} [{r_cur[k + '_lo']:+.2f}, {r_cur[k + '_hi']:+.2f}] | "
             f"native {r_nat[k]:+.2f} [{r_nat[k + '_lo']:+.2f}, {r_nat[k + '_hi']:+.2f}]")
L.append(f"  declared readings, native: {v1.readings(r_nat)}  (current: {v1.readings(r_cur)})")
L.append("")

# ---- 4. V2 root zone: within-month r(SPEI-3, SM z)
sm = xr.open_dataset(CLIMATE_DIR / "soil_moisture_monthly.nc")
cs = pd.read_csv(CLIMATE_DIR / "cells_split.csv")
t = sm.time.to_index()
z = v2.sm_z(sm.sm_root).values[:, cs.iy, cs.ix]
long = pd.DataFrame({"cell_id": np.tile(cs.cell_id.values, len(t)), "year": np.repeat(t.year, len(cs)),
                     "month": np.repeat(t.month, len(cs)), "sm_root": z.ravel()})
out4 = {}
for name, cmv in [("current", cmv_cur), ("native", cmv_nat)]:
    x = cmv.merge(long, on=["cell_id", "year", "month"])
    out4[name] = v2.v2_stats(x, "sm_root")
assert abs(out4["current"]["r_within_spei3_sm"] - 0.198) < 5e-4
L.append("4. V2 root zone, within-month r(SPEI-3, SM z) [95% CI] and the declared reading of comparison 3")
for name in ["current", "native"]:
    o = out4[name]
    L.append(f"  {name:<8} {o['r_within_spei3_sm']:+.3f} [{o['r_within_spei3_sm_lo']:+.3f}, "
             f"{o['r_within_spei3_sm_hi']:+.3f}]; r(VHI, SM z) {o['r_within_vhi_sm']:+.3f}; reading: {o['reading_3']}")
L.append("")

# ---- 5. V3: province-mean SPEI-3, April-June 2022
allc = cells[cells.frac_in > 0]
cur3 = xr.open_dataset(CLIMATE_DIR / "spei3.nc").spei3.values
sel = (time.year == 2022) & (time.month >= 4) & (time.month <= 6)
a_cur = v2.province_mean(cur3, allc)[sel].mean()
a_nat = v2.province_mean(S_native, allc)[sel].mean()
L.append(f"5. V3: province-mean SPEI-3, April-June 2022: current {a_cur:+.2f} | native {a_nat:+.2f} "
         f"(reading needs >= -0.5)")

txt = "\n".join(L)
(TAB / "sensitivity_native_labels.txt").write_text(txt + "\n")
print(txt)
