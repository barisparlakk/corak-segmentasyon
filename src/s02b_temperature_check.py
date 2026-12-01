"""Check found on Tue 1 Dec 2026: were the s02 temperatures smoothed?

In s02, t_month() averages ERA5-Land DAILY_AGGR with ImageCollection.mean(). A composite has a default
projection of EPSG:4326 at 1 degree, so the following .resample("bilinear") interpolates from a ~1 degree
grid instead of ERA5-Land's native ~0.1 degree. Precipitation (no resample) is not affected (checked: identical).

This script re-pulls Tmax / Tmin / Tmean with the native projection restored (setDefaultProjection), then
recomputes Hargreaves PET and SPEI-3 exactly as s03 does, and compares with the current labels.
It writes only data/climate/check_temperature_native.nc and outputs/tables/check_temperature_smoothing.txt;
no existing file is changed.
"""
import numpy as np
import pandas as pd
import xarray as xr

from config import CLIM_END, CLIM_LAST_MONTH, CLIM_START, CLIMATE_DIR, ROOT, SPEI_CUTS, ee_init
from s03_spei import glo_spei, ra_mm_per_day

ee = ee_init()
c = xr.open_dataset(CLIMATE_DIR / "climate_monthly.nc")
lats, lons = c.lat.values, c.lon.values
res = float(round(lons[1] - lons[0], 6))
GRID = {"dimensions": {"width": len(lons), "height": len(lats)},
        "affineTransform": {"scaleX": res, "shearX": 0, "translateX": float(lons[0] - res / 2),
                            "shearY": 0, "scaleY": -res, "translateY": float(lats[0] + res / 2)},
        "crsCode": "EPSG:4326"}
era = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
native = era.first().projection()
months = pd.date_range(f"{CLIM_START}-01-01", f"{CLIM_LAST_MONTH}-01", freq="MS")
BANDS = {"Tmax": "temperature_2m_max", "Tmin": "temperature_2m_min", "Tmean": "temperature_2m"}

out = CLIMATE_DIR / "check_temperature_native.nc"
if not out.exists():
    data = {}
    for name, band in BANDS.items():
        d = {}
        for yr in range(CLIM_START, CLIM_END + 1):
            ms = [m for m in months if m.year == yr]
            img = ee.Image.cat([era.filterDate(m.strftime("%Y-%m-%d"), (m + pd.offsets.MonthBegin()).strftime("%Y-%m-%d"))
                                .select(band).mean().setDefaultProjection(native).subtract(273.15)
                                .resample("bilinear").rename(f"b{m:%Y%m}") for m in ms])
            arr = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": GRID})
            d.update({n: np.asarray(arr[n], float) for n in arr.dtype.names})
        data[name] = (("time", "lat", "lon"), np.stack([d[f"b{m:%Y%m}"] for m in months]))
        print("pulled", name, flush=True)
    xr.Dataset(data, coords={"time": months, "lat": lats, "lon": lons}).to_netcdf(out)
nt = xr.open_dataset(out)

# PET and SPEI-3 exactly as s03
time = c.time.to_index()
mid_doy = (time + np.timedelta64(14, "D")).day_of_year.values
days = time.days_in_month.values
lat2d = np.broadcast_to(lats[:, None], (len(lats), len(lons)))
ra = ra_mm_per_day(lat2d[None], mid_doy[:, None, None])


def spei3_from(t):
    pet = np.clip(0.0023 * ra * (t.Tmean.values + 17.8) * np.sqrt(np.clip(t.Tmax.values - t.Tmin.values, 0, None))
                  * days[:, None, None], 0, None)
    d = c.P.values - pet
    acc = pd.DataFrame(d.reshape(len(time), -1)).rolling(3).sum().to_numpy().reshape(d.shape)
    return glo_spei(acc, time.month.values, time.year.values), pet


s_old, pet_old = spei3_from(c)
s_new, pet_new = spei3_from(nt)
cur = xr.open_dataset(CLIMATE_DIR / "spei3.nc").spei3.values
assert np.nanmax(np.abs(s_old - cur)) < 1e-6, "s03 not reproduced"

lab = pd.read_csv(CLIMATE_DIR / "labels_cell_month.csv")
cells = pd.read_csv(CLIMATE_DIR / "cells.csv")[["cell_id", "iy", "ix"]]
lab = lab.merge(cells, on="cell_id")
ti = pd.Index(time).get_indexer(pd.to_datetime(dict(year=lab.year, month=lab.month, day=1)))
lab["spei3_native"] = s_new[ti, lab.iy, lab.ix]
lab["cls_native"] = np.digitize(lab.spei3_native, SPEI_CUTS)
rough = lambda a: float(np.nanmean(np.abs(np.diff(a, axis=2))))
lab["dm_old"] = lab.spei3 - lab.groupby(["year", "month"]).spei3.transform("mean")
lab["dm_new"] = lab.spei3_native - lab.groupby(["year", "month"]).spei3_native.transform("mean")
L = ["Temperature smoothing check (s02b_temperature_check.py)", "",
     f"Tmean roughness (mean |east-west step|, deg C): s02 file {rough(c.Tmean.values):.3f}, native {rough(nt.Tmean.values):.3f}",
     f"annual PET province-grid mean 1991-2020 (mm): s02 {np.nansum(pet_old[:360], 0).mean() / 30:.0f}, native {np.nansum(pet_new[:360], 0).mean() / 30:.0f}",
     f"labelled cell-months (n = {len(lab)}): r(SPEI-3 current, native) = {lab.spei3.corr(lab.spei3_native):.4f}, "
     f"mean |diff| = {(lab.spei3 - lab.spei3_native).abs().mean():.3f}",
     f"class agreement: {(lab.cls == lab.cls_native).mean():.1%} (train {(lab[lab.split == 'train'].cls == lab[lab.split == 'train'].cls_native).mean():.1%})",
     f"within-month (between-cell) part: SD current {lab.dm_old.std():.3f}, native {lab.dm_new.std():.3f}, "
     f"r between them {lab.dm_old.corr(lab.dm_new):.3f}",
     "", "class cross-table (rows current, columns native; 0 severe .. 3 none):",
     pd.crosstab(lab.cls, lab.cls_native).to_string()]
txt = "\n".join(L)
(ROOT / "outputs" / "tables" / "check_temperature_smoothing.txt").write_text(txt + "\n")
print(txt)
