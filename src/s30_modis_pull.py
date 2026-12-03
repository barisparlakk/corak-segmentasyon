"""Phase 3, track A2: MODIS NDVI and LST, Jan 2000 - Sep 2026, on a 0.0025 degree sub-grid of the climate grid.

Declared in docs/spec.md, "Phase 3", Track A, "A2 pull".
  NDVI: MODIS/061/MOD13Q1 NDVI, SummaryQA <= 1 (0 good, 1 marginal; 2 snow/ice and 3 cloudy dropped).
  LST:  MODIS/061/MOD11A2 LST_Day_1km (Terra only), QC_Day bits 0-1 in {0, 1} (pixel produced) and
        bits 6-7 <= 1 (average LST error <= 2 K). Bit layout checked against the Earth Engine STAC catalog.
  Monthly value: mean of the valid composites whose start date (system:time_start) falls in the month.
  Day_view_time: monthly mean over the LST-valid composites, stored per climate cell (20x20 block mean).
Grid: 0.0025 deg = 1/20 of the 0.05 deg climate grid, same origin as s02 (row r0, col c0 from cells.csv),
  so sub-pixel (r, c) lies in climate cell (iy, ix) = (r // 20, c // 20). 580 rows x 820 cols. Earth Engine
  computes on this grid with its default nearest-neighbour resampling (MODIS sinusoidal -> EPSG:4326);
  LST (1 km) is therefore nearest-neighbour as declared, and NDVI (231 m) too.
Storage (data/modis/, gitignored), one compressed .npz per month, int16, missing = -32768:
  ndvi = NDVI x 10000 (rounded), lst = LST_Day_1km in its native 0.02 K units (K = value x 0.02, rounded),
  vt_cell = mean Day_view_time per climate cell (hours, float32), n_ndvi / n_lst = composites in the month.
Static (data/modis/static.npz, pulled once): ESA/WorldCover/v200 fractions of classes 10, 20, 30, 40 per
  sub-pixel (reduceResolution mean of the 10 m class masks), CGIAR/SRTM90_V4 mean elevation (as s02), and
  in_aoi (sub-pixel centre inside the Malatya polygon, as s07 clips its points).
Cost: every request runs under ee.profilePrinting, whose table gives the EECU-seconds actually used.

Usage: python s30_modis_pull.py test     -> static layers + one month, timed and profiled; writes the projection
       python s30_modis_pull.py run      -> full pull (resume-safe, 4 threads); refuses if the projection > 20 EECU-h
       python s30_modis_pull.py summary  -> Day_view_time trend table from the saved months
"""
import io
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from config import AOI_GEOJSON, CLIM_LAST_MONTH, CLIM_RES, CLIM_X0, CLIM_Y0, CLIMATE_DIR, DATA, ROOT, cell_rc, ee_init

MODE = sys.argv[1] if len(sys.argv) > 1 else "test"
OUT = DATA / "modis"
MDIR = OUT / "months"
TAB = ROOT / "outputs" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
MDIR.mkdir(parents=True, exist_ok=True)
SUB = 20                                   # sub-pixels per climate cell side
FINE = CLIM_RES / SUB                      # 0.0025 deg
MISS = -32768
CAP_EECU_H = 20.0
THREADS = 4

# ---------------------------------------------------------------- grid from the config integers
cells = pd.read_csv(CLIMATE_DIR / "cells.csv")
o = cells[(cells.iy == 0) & (cells.ix == 0)].iloc[0]
R0, C0 = int(o.row), int(o.col)
NY, NX = int(cells.iy.max()) + 1, int(cells.ix.max()) + 1          # 29 x 41
H, W = NY * SUB, NX * SUB                                           # 580 x 820
X0 = round(CLIM_X0 + C0 * CLIM_RES, 9)
Y0 = round(CLIM_Y0 - R0 * CLIM_RES, 9)
GRID = {"dimensions": {"width": W, "height": H},
        "affineTransform": {"scaleX": FINE, "shearX": 0, "translateX": X0,
                            "shearY": 0, "scaleY": -FINE, "translateY": Y0},
        "crsCode": "EPSG:4326"}
LON = X0 + (np.arange(W) + 0.5) * FINE
LAT = Y0 - (np.arange(H) + 0.5) * FINE
_r, _c = cell_rc(LON[None, :].repeat(H, 0), LAT[:, None].repeat(W, 1))
assert np.all(_r == R0 + np.arange(H)[:, None] // SUB) and np.all(_c == C0 + np.arange(W)[None, :] // SUB), \
    "sub-pixel -> cell mapping disagrees with config.cell_rc"
MONTHS = pd.date_range("2000-01-01", f"{CLIM_LAST_MONTH}-01", freq="MS")

ee = ee_init()
NDVI_C = ee.ImageCollection("MODIS/061/MOD13Q1")
LST_C = ee.ImageCollection("MODIS/061/MOD11A2")


def eecu_of(text):
    """Sum of the EECU-s column of an ee.profilePrinting table ('-' rows carry no EECU)."""
    tot = 0.0
    for line in text.splitlines():
        p = line.split()
        if p:
            try:
                tot += float(p[0])
            except ValueError:
                pass
    return tot


def compute(img, grid=GRID):
    """computePixels with retries and backoff; returns (structured array, EECU-s, wall s)."""
    for attempt in range(6):
        buf = io.StringIO()
        t = time.time()
        try:
            with ee.profilePrinting(buf):                  # thread-local hook: opened inside each worker
                arr = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": grid})
            return arr, eecu_of(buf.getvalue()), time.time() - t
        except Exception as e:                             # restricted mode: occasional slow or failed requests
            wait = 20 * 2 ** attempt
            print(f"  retry {attempt + 1} in {wait} s: {str(e)[:150]}", flush=True)
            time.sleep(wait)
    raise RuntimeError("pull failed")


def ndvi_mask(i):
    return i.select("NDVI").updateMask(i.select("SummaryQA").lte(1))


def lst_mask(i):
    qc = i.select("QC_Day")
    ok = qc.bitwiseAnd(3).lte(1).And(qc.rightShift(6).bitwiseAnd(3).lte(1))
    return i.select(["LST_Day_1km", "Day_view_time"]).updateMask(ok)


def month_image(m):
    a, b = m.strftime("%Y-%m-%d"), (m + pd.offsets.MonthBegin()).strftime("%Y-%m-%d")
    nd = NDVI_C.filterDate(a, b).map(ndvi_mask).mean()
    ls = LST_C.filterDate(a, b).map(lst_mask).mean()
    return ee.Image.cat([
        nd.select("NDVI").round().unmask(MISS).toInt16().rename("ndvi"),
        ls.select("LST_Day_1km").round().unmask(MISS).toInt16().rename("lst"),
        ls.select("Day_view_time").multiply(10).round().unmask(MISS).toInt16().rename("vt"),   # 0.01 h
    ])


def composite_counts():
    """Composites per month (start date in the month) for both products, fetched once."""
    f = OUT / "composites.json"
    if f.exists():
        return json.loads(f.read_text())
    out = {}
    for name, c in [("ndvi", NDVI_C), ("lst", LST_C)]:
        ts = c.filterDate("2000-01-01", (MONTHS[-1] + pd.offsets.MonthBegin()).strftime("%Y-%m-%d")) \
              .aggregate_array("system:time_start").getInfo()
        d = pd.to_datetime(ts, unit="ms")
        out[name] = {k: int(v) for k, v in pd.Series(1, index=d.strftime("%Y-%m")).groupby(level=0).sum().items()}
    f.write_text(json.dumps(out, indent=1))
    return out


def block_mean(a):
    """Mean over each 20x20 block of a (H, W) float array with NaN = missing -> (NY, NX)."""
    b = a.reshape(NY, SUB, NX, SUB)
    n = np.isfinite(b).sum((1, 3))
    s = np.nansum(b, (1, 3))
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def save_month(m, counts):
    """Pull one month and save it atomically. Returns (EECU-s, wall s)."""
    key = m.strftime("%Y-%m")
    nn, nl = counts["ndvi"].get(key, 0), counts["lst"].get(key, 0)
    eecu = wall = 0.0
    if nn == 0 and nl == 0:
        ndvi = np.full((H, W), MISS, np.int16)
        lst = np.full((H, W), MISS, np.int16)
        vt = np.full((H, W), MISS, np.int16)
    else:
        assert nn > 0 and nl > 0, (key, nn, nl)            # only Jan 2000 is empty in both (checked in test)
        arr, eecu, wall = compute(month_image(m))
        ndvi, lst, vt = (np.asarray(arr[k], np.int16) for k in ("ndvi", "lst", "vt"))
    vtf = np.where(vt == MISS, np.nan, vt / 100.0)
    tmp = MDIR / f"{key}.tmp.npz"
    np.savez_compressed(tmp, ndvi=ndvi, lst=lst, vt_cell=block_mean(vtf).astype("float32"),
                        n_ndvi=nn, n_lst=nl, eecu_s=eecu, wall_s=wall)
    os.replace(tmp, MDIR / f"{key}.npz")
    return eecu, wall


def pull_static():
    """WorldCover class fractions and SRTM mean elevation, in row strips; in_aoi computed locally."""
    f = OUT / "static.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    wc = ee.ImageCollection("ESA/WorldCover/v200").first()
    fr = ee.Image.cat([wc.eq(k).toFloat().rename(f"f{k}") for k in (10, 20, 30, 40)])
    fr = fr.reduceResolution(ee.Reducer.mean(), maxPixels=65535)
    dem = ee.Image("CGIAR/SRTM90_V4").select("elevation").toFloat() \
        .reduceResolution(ee.Reducer.mean(), maxPixels=65535).rename("elev")
    img = fr.addBands(dem)
    names = ["f10", "f20", "f30", "f40", "elev"]
    parts, eecu, wall = {n: [] for n in names}, 0.0, 0.0
    step = 58                                                   # 10 strips of 58 rows
    for r in range(0, H, step):
        g = json.loads(json.dumps(GRID))
        g["dimensions"]["height"] = step
        g["affineTransform"]["translateY"] = Y0 - r * FINE
        arr, e, w = compute(img, g)
        eecu, wall = eecu + e, wall + w
        for n in names:
            parts[n].append(np.asarray(arr[n], np.float32))
        print(f"  static strip rows {r}-{r + step - 1}: {w:.1f} s, {e:.1f} EECU-s", flush=True)
    st = {n: np.vstack(parts[n]) for n in names}
    import shapely
    import geopandas as gpd
    aoi = gpd.read_file(AOI_GEOJSON).geometry.union_all()
    xx, yy = np.meshgrid(LON, LAT)
    st["in_aoi"] = shapely.contains_xy(aoi, xx, yy)
    st["eecu_s"], st["wall_s"] = np.float64(eecu), np.float64(wall)
    st["lon"], st["lat"] = LON, LAT
    tmp = OUT / "static.tmp.npz"
    np.savez_compressed(tmp, **st)
    os.replace(tmp, f)
    return st


def check_static(st):
    e = block_mean(np.where(np.isfinite(st["elev"]), st["elev"], np.nan))
    ce = cells.set_index(["iy", "ix"]).elev
    d = np.array([e[iy, ix] - v for (iy, ix), v in ce.items()])
    fsum = st["f10"] + st["f20"] + st["f30"] + st["f40"]
    print(f"static check: block-mean SRTM minus cells.csv elev (s02, same asset): median |d| "
          f"{np.nanmedian(np.abs(d)):.2f} m, max |d| {np.nanmax(np.abs(d)):.2f} m")
    print(f"  WorldCover fractions in [0, 1]: {bool(np.nanmin(fsum) >= 0 and np.nanmax(fsum) <= 1 + 1e-5)}; "
          f"sub-pixels in AOI {int(st['in_aoi'].sum())}; 'all' (veg >= 2/3) in AOI "
          f"{int(((fsum >= 2 / 3) & st['in_aoi']).sum())}")
    assert np.nanmax(np.abs(d)) < 25, "sub-grid elevation does not match the climate grid: offset or flip"
    return d


# ---------------------------------------------------------------- modes
if MODE == "test":
    lines = []
    counts = composite_counts()
    empty = [str(m.strftime("%Y-%m")) for m in MONTHS
             if counts["ndvi"].get(m.strftime("%Y-%m"), 0) == 0 or counts["lst"].get(m.strftime("%Y-%m"), 0) == 0]
    lines.append(f"months {MONTHS[0]:%Y-%m}..{MONTHS[-1]:%Y-%m}: {len(MONTHS)}; months with no NDVI or no LST "
                 f"composite: {empty}")
    lines.append(f"composites per month: NDVI {pd.Series(counts['ndvi']).describe()[['min', 'max']].to_dict()}, "
                 f"LST {pd.Series(counts['lst']).describe()[['min', 'max']].to_dict()}")
    t = time.time()
    st = pull_static()
    lines.append(f"static layers: {time.time() - t:.0f} s wall, {float(st['eecu_s']):.1f} EECU-s")
    check_static(st)
    m = pd.Timestamp("2025-07-01")
    e, w = save_month(m, counts)
    z = np.load(MDIR / "2025-07.npz")
    inside = st["in_aoi"]
    for k in ("ndvi", "lst"):
        a = z[k]
        share = float((a[inside] == MISS).mean())
        lines.append(f"test month 2025-07 {k}: missing share in AOI {share:.3f}; valid range "
                     f"{a[a != MISS].min()}..{a[a != MISS].max()}")
        assert (a != MISS).any(), (k, "all missing: masked-pixel handling is wrong")
    lines.append(f"test month: {w:.1f} s wall, {e:.2f} EECU-s (ee.profilePrinting)")
    n_req = sum(1 for m_ in MONTHS if counts["ndvi"].get(m_.strftime("%Y-%m"), 0) > 0)
    proj = (n_req * e + float(st["eecu_s"])) / 3600
    proj_wall = n_req * w / THREADS / 3600
    lines.append(f"projection: {n_req} month requests x {e:.2f} EECU-s + static {float(st['eecu_s']):.1f} EECU-s "
                 f"= {proj:.3f} EECU-h (cap {CAP_EECU_H}); wall about {proj_wall:.2f} h with {THREADS} threads")
    lines.append("estimate method: EECU-seconds measured by Earth Engine's own profiler (sum of the EECU-s column "
                 "of ee.profilePrinting) for the test month, times the number of month requests, plus the static pull")
    lines.append("VERDICT: " + ("OK to run" if proj <= CAP_EECU_H else "ABORT, above the cap"))
    txt = "\n".join(lines)
    print(txt)
    (TAB / "M_pull_test.txt").write_text(txt + "\n")
    (OUT / "pull_test.json").write_text(json.dumps({"eecu_h_projected": proj, "month_eecu_s": e,
                                                    "month_wall_s": w}))
    sys.exit(0)

if MODE == "run":
    pt = OUT / "pull_test.json"
    assert pt.exists(), "run 's30_modis_pull.py test' first"
    proj = json.loads(pt.read_text())["eecu_h_projected"]
    if proj > CAP_EECU_H:
        sys.exit(f"projected {proj:.2f} EECU-h > {CAP_EECU_H}: full pull aborted")
    counts = composite_counts()
    pull_static()
    todo = [m for m in MONTHS if not (MDIR / f"{m:%Y-%m}.npz").exists()]
    print(f"{len(MONTHS) - len(todo)} months already saved, {len(todo)} to pull (projection {proj:.3f} EECU-h)",
          flush=True)
    t0, used, lock = time.time(), [0.0], threading.Lock()
    with ThreadPoolExecutor(THREADS) as ex:
        futs = {ex.submit(save_month, m, counts): m for m in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            e, w = fu.result()
            with lock:
                used[0] += e
            print(f"{futs[fu]:%Y-%m} done ({i}/{len(todo)}): {w:.0f} s, {e:.1f} EECU-s; total "
                  f"{used[0] / 3600:.3f} EECU-h, {time.time() - t0:.0f} s", flush=True)
            if used[0] / 3600 > CAP_EECU_H:
                for f_ in futs:
                    f_.cancel()
                sys.exit("EECU cap reached: stopping")
    missing = [f"{m:%Y-%m}" for m in MONTHS if not (MDIR / f"{m:%Y-%m}.npz").exists()]
    assert not missing, missing
    print(f"all {len(MONTHS)} months saved; this run {used[0] / 3600:.3f} EECU-h, {(time.time() - t0) / 3600:.2f} h")
    MODE = "summary"

if MODE == "summary":
    st = pull_static()
    sp = pd.read_csv(CLIMATE_DIR / "cells_split.csv")
    nb = sp[sp.split != "buffer"]
    rows, eecu, wall = [], 0.0, 0.0
    for m in MONTHS:
        z = np.load(MDIR / f"{m:%Y-%m}.npz")
        vt = z["vt_cell"][nb.iy, nb.ix]
        eecu, wall = eecu + float(z["eecu_s"]), wall + float(z["wall_s"])
        rows.append({"year": m.year, "month": m.month, "view_time_h": np.nanmean(vt) if np.isfinite(vt).any()
                     else np.nan, "n_ndvi": int(z["n_ndvi"]), "n_lst": int(z["n_lst"])})
    vt = pd.DataFrame(rows)
    vt.to_csv(TAB / "M_pull_viewtime.csv", index=False, float_format="%.3f")
    gs = vt[vt.month.between(4, 10)].groupby("year").view_time_h.mean()
    slope = np.polyfit(gs.index, gs.values, 1)[0]
    lines = [f"months saved: {len(MONTHS)}; total EECU {(eecu + float(st['eecu_s'])) / 3600:.3f} h "
             f"(months {eecu / 3600:.3f}, static {float(st['eecu_s']) / 3600:.3f}); summed request wall "
             f"{(wall + float(st['wall_s'])) / 3600:.2f} h",
             "Terra Day_view_time, province mean over non-buffer cells, April-October mean per year (local solar h):",
             "  " + ", ".join(f"{y}: {v:.2f}" for y, v in gs.items()),
             f"  linear trend {slope * 60:.2f} min/year ({slope * 60 * (gs.index[-1] - gs.index[0]):.0f} min over "
             f"{gs.index[0]}-{gs.index[-1]})"]
    txt = "\n".join(lines)
    print(txt)
    (TAB / "M_pull_summary.txt").write_text(txt + "\n")
