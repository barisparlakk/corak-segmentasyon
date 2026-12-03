"""Build the static web map's data from the local map products (no Earth Engine).

Reads outputs/maps/*.tif and writes, under web/data/:
  vhi_YYYY_MM.png, vhi_season_YYYY.png        VHI coloured by the Kogan classes, 90 m, EPSG:3857
  spei3_YYYY_MM.png, spei3_season_YYYY.png    SPEI-3 classes on the CHIRPS cells, same grid
  model_YYYY_MM.png, model_season_YYYY.png    final-model classes (s28_final_model.py product), same grid
  cells.geojson                               the 597 climate cells touching the province
  series.json                                 per cell: monthly mean VHI (from the maps), SPEI-3 and the
                                              ERA5-Land root-zone (0-28 cm) soil-moisture z of V2 (s24b),
                                              and the final model's class (0-3)
  layers.json                                 layer list and the image corners for MapLibre

Every PNG shares one EPSG:3857 grid, so one set of corner coordinates fits all overlays.
Run: .venv/bin/python web/build_tiles.py
"""
import json
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import AOI_GEOJSON, CLIMATE_DIR  # noqa: E402

MAPS = ROOT / "outputs" / "maps"
OUT = ROOT / "web" / "data"
OUT.mkdir(parents=True, exist_ok=True)

# class code 0..3 = severe, moderate, mild, none (same as s20_finalize_maps.py)
COLORS = ["#7f0000", "#e34a33", "#fdbb84", "#31a354"]
NAMES_TR = ["Şiddetli", "Orta", "Hafif", "Yok"]

# ---- one EPSG:3857 grid over the province. 90 m on the ground is ~115 m in web-mercator units
# at 38.5° N (scale 1/cos(lat) = 1.28)
aoi = gpd.read_file(AOI_GEOJSON)
aoi_m = aoi.to_crs(3857)
RES = 90 / np.cos(np.radians(38.5))
x0, y0, x1, y1 = aoi_m.total_bounds
x0, y1 = np.floor(x0 / RES) * RES, np.ceil(y1 / RES) * RES
W, H = int(np.ceil((x1 - x0) / RES)), int(np.ceil((y1 - y0) / RES))
DST_T = from_origin(x0, y1, RES, RES)
X1, Y0 = x0 + W * RES, y1 - H * RES
INSIDE = ~geometry_mask(aoi_m.geometry, (H, W), DST_T)

lon0, lat0, lon1, lat1 = transform_bounds(3857, 4326, x0, Y0, X1, y1)
CORNERS = [[lon0, lat1], [lon1, lat1], [lon1, lat0], [lon0, lat0]]  # MapLibre order: TL, TR, BR, BL


def palette_png(codes, path):
    """codes: uint8 class codes 0..3, anything else transparent. Written as a 5-colour PNG."""
    pal = []
    for h in COLORS:
        pal += [int(h[i:i + 2], 16) for i in (1, 3, 5)]
    pal += [0, 0, 0]  # index 4 = transparent
    a = np.where((codes <= 3) & INSIDE, codes, 4).astype(np.uint8)
    im = Image.fromarray(a, mode="P")
    im.putpalette(pal)
    im.save(path, optimize=True, transparency=4)


def warp(src_path, resampling):
    dst = np.full((H, W), 255, np.float32)
    with rasterio.open(src_path) as s:
        nod = s.nodata
        # read a reduced level first for the 30 m rasters (an overview exists at 2, 4, 8, 16)
        factor = 2 if s.res[0] < 50 else 1
        # nearest here: GDAL's average on a decimated read of these uint8 COGs gave values about
        # half the true mean (checked 29 Nov); the averaging to 90 m happens in reproject below
        a = s.read(1, out_shape=(s.height // factor, s.width // factor),
                   resampling=Resampling.nearest).astype(np.float32)
        t = s.transform * s.transform.scale(s.width / a.shape[1], s.height / a.shape[0])
        a[a == nod] = np.nan
        reproject(a, dst, src_transform=t, src_crs=s.crs, dst_transform=DST_T, dst_crs=3857,
                  resampling=resampling, src_nodata=np.nan, dst_nodata=np.nan)
    return dst


def vhi_codes(v):
    c = np.digitize(v, [20, 30, 40]).astype(np.uint8)
    c[~np.isfinite(v)] = 255
    return c


def class_codes(v):
    c = np.where(np.isfinite(v), v, 255)
    return c.astype(np.uint8)


# ---- cells and the per-cell zone raster on the web grid
cells = gpd.read_file(CLIMATE_DIR / "cells.gpkg")
cells = cells[cells.intersects(aoi.geometry.union_all())].copy()
cells_m = cells.to_crs(3857)
zone = rasterize(zip(cells_m.geometry, range(len(cells_m))), (H, W), transform=DST_T, fill=-1, dtype="int32")
zone[~INSIDE] = -1
zflat = zone.ravel()
valid_zone = zflat >= 0


def cell_means(v):
    """Mean of v over each cell's pixels inside the province (NaN where < 20 valid pixels)."""
    f = v.ravel()
    ok = valid_zone & np.isfinite(f)
    s = np.bincount(zflat[ok], weights=f[ok], minlength=len(cells_m))
    n = np.bincount(zflat[ok], minlength=len(cells_m))
    return np.where(n >= 20, s / np.maximum(n, 1), np.nan)


layers = {"vhi_month": [], "vhi_season": [], "spei_month": [], "spei_season": [], "model_month": [], "model_season": []}
vhi_series = {}

for p in sorted(MAPS.glob("vhi_*.tif")):
    m = re.match(r"vhi_(season_)?(\d{4})(?:_(\d{2}))?\.tif", p.name)
    if not m:
        continue
    season, y, mo = bool(m.group(1)), int(m.group(2)), m.group(3)
    v = warp(p, Resampling.average)
    key = f"vhi_season_{y}" if season else f"vhi_{y}_{mo}"
    palette_png(vhi_codes(v), OUT / f"{key}.png")
    if season:
        layers["vhi_season"].append({"id": key, "year": y})
    else:
        layers["vhi_month"].append({"id": key, "year": y, "month": int(mo)})
        vhi_series[(y, int(mo))] = cell_means(v)
    print(key, flush=True)

for p in sorted(MAPS.glob("spei3_*_class.tif")):
    m = re.match(r"spei3_(season_)?(\d{4})(?:_(\d{2}))?_class\.tif", p.name)
    if not m:
        continue
    season, y, mo = bool(m.group(1)), int(m.group(2)), m.group(3)
    v = warp(p, Resampling.nearest)
    key = f"spei3_season_{y}" if season else f"spei3_{y}_{mo}"
    palette_png(class_codes(v), OUT / f"{key}.png")
    if season:
        layers["spei_season"].append({"id": key, "year": y})
    else:
        layers["spei_month"].append({"id": key, "year": y, "month": int(mo)})
    print(key, flush=True)

for p in sorted(MAPS.glob("model_*_class.tif")):
    m = re.match(r"model_(season_)?(\d{4})(?:_(\d{2}))?_class\.tif", p.name)
    if not m:
        continue
    season, y, mo = bool(m.group(1)), int(m.group(2)), m.group(3)
    v = warp(p, Resampling.nearest)
    key = f"model_season_{y}" if season else f"model_{y}_{mo}"
    palette_png(class_codes(v), OUT / f"{key}.png")
    layers["model_season" if season else "model_month"].append({"id": key, "year": y, **({} if season else {"month": int(mo)})})
    print(key, flush=True)

# ---- per-cell series: VHI from the maps (what the viewer sees), SPEI-3 from the labels
lab = pd.read_csv(CLIMATE_DIR / "labels_cell_month.csv")
lab = lab[lab.month.between(4, 10)]
import xarray as xr  # noqa: E402
from s24b_validation_sm import sm_z  # noqa: E402
smz = sm_z(xr.open_dataset(CLIMATE_DIR / "soil_moisture_monthly.nc").sm_root).values
t_sm = pd.Index(xr.open_dataset(CLIMATE_DIR / "soil_moisture_monthly.nc").time.to_index())
ixy = pd.read_csv(CLIMATE_DIR / "cells.csv").set_index("cell_id")[["iy", "ix"]]
months = sorted(vhi_series)
ti_sm = [t_sm.get_loc(pd.Timestamp(y, m, 1)) if pd.Timestamp(y, m, 1) in t_sm else None for y, m in months]
mod = pd.read_csv(ROOT / "outputs" / "tables" / "final_model_predictions.csv.gz",
                  usecols=["cell_id", "year", "month", "model_class"]).set_index(["cell_id", "year", "month"]).model_class
series = {}
for i, cid in enumerate(cells_m.cell_id.astype(int)):
    s = lab[lab.cell_id == cid].set_index(["year", "month"]).spei3
    series[str(cid)] = {
        "vhi": [None if not np.isfinite(vhi_series[k][i]) else round(float(vhi_series[k][i]), 1) for k in months],
        "spei3": [None if k not in s.index else round(float(s[k]), 2) for k in months],
        "sm": [None if t is None or not np.isfinite(smz[t, ixy.iy[cid], ixy.ix[cid]])
               else round(float(smz[t, ixy.iy[cid], ixy.ix[cid]]), 2) for t in ti_sm],
        "model": [None if (cid, y, m) not in mod.index else int(mod[(cid, y, m)]) for y, m in months],
    }
json.dump({"months": [f"{y}-{m:02d}" for y, m in months], "cells": series},
          open(OUT / "series.json", "w"), separators=(",", ":"))

cg = cells[["cell_id", "frac_in", "elev", "geometry"]].copy()
cg["cell_id"] = cg.cell_id.astype(int)
cg["elev"] = cg.elev.round(0)
cg["frac_in"] = cg.frac_in.round(2)
cg.to_file(OUT / "cells.geojson", driver="GeoJSON", COORDINATE_PRECISION=5)
aoi[["geometry"]].to_file(OUT / "province.geojson", driver="GeoJSON", COORDINATE_PRECISION=5)

for k in layers:
    layers[k].sort(key=lambda d: (d["year"], d.get("month", 0)))
json.dump({"corners": CORNERS, "colors": COLORS, "names": NAMES_TR, "layers": layers},
          open(OUT / "layers.json", "w"), indent=1)
print(f"grid {W}x{H} at {RES:.1f} m (3857), {sum(len(v) for v in layers.values())} overlays, "
      f"{len(cells_m)} cells")
