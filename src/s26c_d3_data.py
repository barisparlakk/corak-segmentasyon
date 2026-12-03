"""Phase 2, D3 data: monthly NDVI and LST at 90 m for every season (mechanics: docs/spec.md, "D3 mechanics").

  python s26c_d3_data.py export   start one batch export per year (14 bands: NDVI_04..10, LST_04..10, int16)
  python s26c_d3_data.py status   task states and EECU usage
  python s26c_d3_data.py cancel_queued   cancel exports still waiting in the queue
  python s26c_d3_data.py fetch    read finished assets, compute the other years interactively, on the 90 m grid -> data/dl/d3_ndvi_lst_90m.npz, with the
                                  90 m vegetation mask (>= 5 of 9 vegetation pixels in data/ref/vegmask.tif)

Composites are s17's (NDVI = median Landsat 8/9 L2, LST = median TOA band 10, deg C), aggregated 30 m -> 90 m by
mean. Scaling: NDVI x 10000, LST x 100. Missing = -32768.
"""
import json
import sys

import numpy as np
import rasterio

from config import AOI_GEOJSON, CRS_UTM, DATA, GEE_PROJECT, ROOT, SEASON_MONTHS, STUDY_END, STUDY_START, \
    UTM_TRANSFORM, ee_init

ee = ee_init()
YEARS = list(range(STUDY_START, STUDY_END + 1))
T90 = [90, 0, 15, 0, -90, 15]
LEFT, TOP, W, H = 347145, 4335585, 1847, 1576        # the 90 m grid over the 30 m vegetation mask's extent
NODATA = -32768
aoi = ee.Geometry(json.loads(AOI_GEOJSON.read_text())["geometry"])
asset = lambda y: f"projects/{GEE_PROJECT}/assets/d3_ndvi_lst_90m_{y}"
BANDS = [f"NDVI_{m:02d}" for m in SEASON_MONTHS] + [f"LST_{m:02d}" for m in SEASON_MONTHS]


def year_image(y):
    import s17_vhi_climatology as s17
    ims = [s17.monthly(y, m) for m in SEASON_MONTHS]
    img = ee.Image.cat([i.select("NDVI").multiply(10000) for i in ims] + [i.select("LST").multiply(100) for i in ims])
    img = img.rename(BANDS).round().toInt16().setDefaultProjection(crs=CRS_UTM, crsTransform=UTM_TRANSFORM)
    return img.reduceResolution(ee.Reducer.mean(), maxPixels=16).reproject(crs=CRS_UTM, crsTransform=T90) \
        .round().toInt16().clip(aoi)


mode = sys.argv[1] if len(sys.argv) > 1 else "status"
if mode == "export":
    for y in YEARS:
        ee.batch.Export.image.toAsset(image=year_image(y), description=f"d3_ndvi_lst_90m_{y}", assetId=asset(y),
                                      region=aoi, crs=CRS_UTM, crsTransform=T90, maxPixels=1e10).start()
        print("started", asset(y), flush=True)
elif mode == "status":
    tot, done = 0.0, 0
    for t in ee.data.getTaskList()[:60]:
        if t.get("description", "").startswith("d3_ndvi_lst_90m_"):
            e = float(t.get("batch_eecu_usage_seconds", 0) or 0)
            tot += e
            done += t["state"] == "COMPLETED"
            print(t["description"], t["state"], f"{e:.0f} EECU-s", t.get("error_message", ""))
    print(f"completed {done}/{len(YEARS)}, total {tot / 3600:.2f} EECU-hours")
elif mode == "cancel_queued":
    for t in ee.data.getTaskList()[:60]:
        if t.get("description", "").startswith("d3_ndvi_lst_90m_") and t["state"] == "READY":
            ee.data.cancelTask(t["id"])
            print("cancelled", t["description"])
elif mode == "fetch":
    # A year whose export finished is read from its asset. The others are computed interactively, one request per
    # month and quarter of the grid, 8 in parallel: the batch queue runs one export at a time (~40 min a year).
    import time
    from concurrent.futures import ThreadPoolExecutor

    out = np.full((len(YEARS), 2, len(SEASON_MONTHS), H, W), NODATA, np.int16)
    rows = np.array_split(np.arange(H), 4)
    done = {t["description"][-4:] for t in ee.data.getTaskList()[:60]
            if t.get("description", "").startswith("d3_ndvi_lst_90m_") and t["state"] == "COMPLETED"}

    def grid(r):
        return {"dimensions": {"width": W, "height": len(r)},
                "affineTransform": {"scaleX": 90, "shearX": 0, "translateX": LEFT,
                                    "shearY": 0, "scaleY": -90, "translateY": TOP - 90 * int(r[0])},
                "crsCode": CRS_UTM}

    def job(i, y, mi, r):
        if str(y) in done:
            img = ee.Image(asset(y)).select([BANDS[mi], BANDS[mi + len(SEASON_MONTHS)]])
        else:
            img = year_image(y).select([BANDS[mi], BANDS[mi + len(SEASON_MONTHS)]])
        img = img.unmask(NODATA)
        for attempt in range(4):
            try:
                a = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": grid(r)})
                break
            except Exception as e:                       # transient EE errors: wait and retry
                if attempt == 3:
                    raise
                time.sleep(30 * (attempt + 1))
        out[i, 0, mi, r] = a[BANDS[mi]]
        out[i, 1, mi, r] = a[BANDS[mi + len(SEASON_MONTHS)]]
        return y, mi

    jobs = [(i, y, mi, r) for i, y in enumerate(YEARS) for mi in range(len(SEASON_MONTHS)) for r in rows]
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        for k, _ in enumerate(ex.map(lambda a: job(*a), jobs)):
            if (k + 1) % 28 == 0:
                print(f"{k + 1}/{len(jobs)} blocks, {time.time() - t0:.0f} s", flush=True)
    print(f"read from assets: {sorted(done)}; computed interactively: the other years", flush=True)
    with rasterio.open(DATA / "ref" / "vegmask.tif") as src:
        assert src.transform.c == LEFT + 30 and src.transform.f == TOP - 30, src.transform
        v = src.read(1) > 0
    vp = np.zeros((H * 3, W * 3), bool)
    vp[1:1 + v.shape[0], 1:1 + v.shape[1]] = v              # the 30 m mask starts one pixel in from the 90 m grid
    veg = vp.reshape(H, 3, W, 3).sum((1, 3)) >= 5
    np.savez_compressed(DATA / "dl" / "d3_ndvi_lst_90m.npz", data=out, veg=veg, years=np.array(YEARS),
                        months=np.array(SEASON_MONTHS), transform=np.array([90, 0, LEFT, 0, -90, TOP]))
    valid = out[:, 0] != NODATA
    print(f"saved: {out.shape}, vegetation pixels {veg.sum()} ({veg.mean():.1%}), "
          f"valid NDVI on vegetation {valid[:, :, veg].mean():.1%}")
