"""Phase 2, V2/V3 input: ERA5-Land monthly volumetric soil water, layers 1-4, on the CHIRPS cell grid.

Declared in docs/spec.md, "Phase 2" (V2) and its addendum (layers 3-4 added).
Source: ECMWF/ERA5_LAND/MONTHLY_AGGR in Earth Engine (no CDS account), 1991-01 to CLIM_LAST_MONTH,
bilinearly resampled onto the same 0.05 degree grid as s02 (same GRID dict, same pull()).
Layers: 1 = 0-7 cm, 2 = 7-28 cm, 3 = 28-100 cm, 4 = 100-289 cm (m3/m3).
Root zone (V2 primary) = (7 * L1 + 21 * L2) / 28.
Anomalies (z per cell and calendar month against 1991-2020) are computed in s24, not stored here.

Usage: python s23_soil_moisture.py test   -> times one month only
       python s23_soil_moisture.py        -> full pull, data/climate/soil_moisture_monthly.nc
"""
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr

from config import CLIM_END, CLIM_LAST_MONTH, CLIM_START, CLIMATE_DIR, ee_init

ee = ee_init()
ref = xr.open_dataset(CLIMATE_DIR / "climate_monthly.nc")
lats, lons = ref.lat.values, ref.lon.values
res = float(round(lons[1] - lons[0], 6))
GRID = {
    "dimensions": {"width": len(lons), "height": len(lats)},
    "affineTransform": {"scaleX": res, "shearX": 0, "translateX": float(lons[0] - res / 2),
                        "shearY": 0, "scaleY": -res, "translateY": float(lats[0] + res / 2)},
    "crsCode": "EPSG:4326",
}
col = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
BANDS = [f"volumetric_soil_water_layer_{i}" for i in range(1, 5)]
months = pd.date_range(f"{CLIM_START}-01-01", f"{CLIM_LAST_MONTH}-01", freq="MS")


def month_img(m):
    img = col.filterDate(m.strftime("%Y-%m-%d"), (m + pd.offsets.MonthBegin()).strftime("%Y-%m-%d")).first()
    return img.select(BANDS, [f"sm{i}_{m:%Y%m}" for i in range(1, 5)]).resample("bilinear")


def pull(ms):
    img = ee.Image.cat([month_img(m) for m in ms])
    for attempt in range(4):
        try:
            arr = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": GRID})
            return {n: np.asarray(arr[n], dtype="float64") for n in arr.dtype.names}
        except Exception as e:  # restricted mode: occasional slow or failed requests
            print("  retry", attempt + 1, str(e)[:120])
            time.sleep(20)
    raise RuntimeError("pull failed")


if len(sys.argv) > 1 and sys.argv[1] == "test":
    t = time.time()
    a = pull(months[-1:])
    print(f"one month: {time.time() - t:.1f} s; layer 1 range {np.nanmin(a[f'sm1_{months[-1]:%Y%m}']):.3f}"
          f"-{np.nanmax(a[f'sm1_{months[-1]:%Y%m}']):.3f}")
    sys.exit()

n = col.filterDate(months[0].strftime("%Y-%m-%d"), (months[-1] + pd.offsets.MonthBegin()).strftime("%Y-%m-%d")).size().getInfo()
assert n == len(months), (n, len(months))
out, t0 = {}, time.time()
for yr in range(CLIM_START, CLIM_END + 1):
    out.update(pull([m for m in months if m.year == yr]))
    print(yr, f"{time.time() - t0:.0f} s", flush=True)
ds = xr.Dataset({f"sm{i}": (("time", "lat", "lon"), np.stack([out[f"sm{i}_{m:%Y%m}"] for m in months]))
                 for i in range(1, 5)}, coords={"time": months, "lat": lats, "lon": lons})
ds["sm_root"] = (7 * ds.sm1 + 21 * ds.sm2) / 28
for v, d in {"sm1": "0-7 cm", "sm2": "7-28 cm", "sm3": "28-100 cm", "sm4": "100-289 cm",
             "sm_root": "0-28 cm, depth-weighted 7:21"}.items():
    ds[v].attrs = {"units": "m3 m-3", "long_name": f"ERA5-Land volumetric soil water {d}"}
ds.attrs["source"] = "ECMWF/ERA5_LAND/MONTHLY_AGGR via Earth Engine, bilinear onto the CHIRPS 0.05 deg grid"
ds.to_netcdf(CLIMATE_DIR / "soil_moisture_monthly.nc")
print("saved", ds.sm1.shape, "NaN share layer 1:", float(np.isnan(ds.sm1).mean().round(3)))
