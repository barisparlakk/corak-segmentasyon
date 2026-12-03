"""Phase 2, D3 go/no-go (declared in docs/spec.md, "D3: patch CNN (optional)"): the Earth Engine cost of one
month's chips, scaled to the 76 training year-months. Go only if <= 60 EECU-hours.

D3 needs leave-one-year-out VHI on patches, so it needs the monthly NDVI and LST composites themselves (the local
VHI maps use references from all training years). This probe exports ONE training month, July 2019, of the s17
composite (NDVI from Landsat L2, LST from TOA band 10, monthly medians) aggregated from 30 m to 90 m by mean, over
the whole province (an upper bound: D3 would only need the training and test cells), as a batch task, and reads
the task's reported EECU usage. No label or model output is involved.

Output: a probe asset projects/<GEE_PROJECT>/assets/d3_probe_2019_07 (int16; can be deleted afterwards) and
outputs/tables/d3_probe.txt
"""
import json
import time

import sys

from config import AOI_GEOJSON, CRS_UTM, GEE_PROJECT, ROOT, UTM_TRANSFORM, ee_init
import s17_vhi_climatology as s17

ee = ee_init()
YEAR, MONTH, N_MONTHS, LIMIT = 2019, 7, 76, 60.0
aoi = ee.Geometry(json.loads(AOI_GEOJSON.read_text())["geometry"])
img = s17.monthly(YEAR, MONTH)
img = (ee.Image.cat(img.select("NDVI").multiply(10000), img.select("LST").multiply(100)).round().toInt16()
       .setDefaultProjection(crs=CRS_UTM, crsTransform=UTM_TRANSFORM))   # a composite has no 30 m grid of its own
img = (img.reduceResolution(ee.Reducer.mean(), maxPixels=16)
       .reproject(crs=CRS_UTM, crsTransform=[90, 0, 15, 0, -90, 15]).toInt16().clip(aoi))
asset = f"projects/{GEE_PROJECT}/assets/d3_probe_{YEAR}_{MONTH:02d}"
task = ee.batch.Export.image.toAsset(image=img, description=f"d3_probe_{YEAR}_{MONTH:02d}", assetId=asset,
                                     region=aoi, crs=CRS_UTM, crsTransform=[90, 0, 15, 0, -90, 15], maxPixels=1e10)
task.start()
t0 = time.time()
print("started", asset, flush=True)
while True:
    st = ee.data.getTaskStatus(task.id)[0]
    if st["state"] in ("COMPLETED", "FAILED", "CANCELLED"):
        break
    time.sleep(20)
if st["state"] != "COMPLETED":
    sys.exit(f"task {st['state']}: {st.get('error_message', '')} (no decision written)")
eecu_s = float(st["batch_eecu_usage_seconds"])
h1 = eecu_s / 3600
L = ["D3 go/no-go probe (s26b_d3_probe.py)", "",
     f"task {st['state']} after {time.time() - t0:.0f} s; {st.get('error_message', '')}",
     f"one month ({YEAR}-{MONTH:02d}, NDVI + LST, 90 m, whole province): {eecu_s:.0f} EECU-seconds = {h1:.3f} EECU-hours",
     f"scaled to {N_MONTHS} training year-months: {h1 * N_MONTHS:.1f} EECU-hours (limit {LIMIT:.0f})",
     f"decision: {'GO' if h1 * N_MONTHS <= LIMIT else 'NO-GO'}"]
txt = "\n".join(L)
(ROOT / "outputs" / "tables" / "d3_probe.txt").write_text(txt + "\n")
print(txt)
