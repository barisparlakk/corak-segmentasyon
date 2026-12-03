"""Phase 3, track A check 2 (label-free): Day_view_time drift of Aqua MYD11A2 against Terra MOD11A2.

Province mean (reduceRegion over the Malatya polygon, native 1 km MODIS grid) of the monthly mean Day_view_time
over LST-valid composites, with s30's QC rule (QC_Day bits 0-1 in {0, 1}, bits 6-7 <= 1), April-October,
Jul 2002 - Sep 2026. Only view times are pulled, no LST values. Cost from ee.profilePrinting.

Outputs: outputs/tables/M_aqua_viewtime.csv (year, month, terra_h, aqua_h), M_aqua_viewtime.txt
"""
import io
import json

import pandas as pd

from config import AOI_GEOJSON, CLIM_LAST_MONTH, ROOT, ee_init

ee = ee_init()
TAB = ROOT / "outputs" / "tables"
gj = json.loads(AOI_GEOJSON.read_text())
aoi = ee.Geometry(gj["features"][0]["geometry"] if "features" in gj else gj["geometry"])
MONTHS = [m for m in pd.date_range("2002-07-01", f"{CLIM_LAST_MONTH}-01", freq="MS") if 4 <= m.month <= 10]


def vt(i):
    qc = i.select("QC_Day")
    ok = qc.bitwiseAnd(3).lte(1).And(qc.rightShift(6).bitwiseAnd(3).lte(1))
    return i.select("Day_view_time").multiply(0.1).updateMask(ok)


def series(coll):
    c = ee.ImageCollection(coll)
    proj = c.first().select("Day_view_time").projection()

    def f(d):
        d = ee.Date(d)
        s = c.filterDate(d, d.advance(1, "month"))
        v = ee.Algorithms.If(s.size().gt(0),
                             s.map(vt).mean().reduceRegion(ee.Reducer.mean(), aoi, crs=proj, scale=1000,
                                                           maxPixels=1e8).get("Day_view_time"), None)
        return ee.Feature(None, {"d": d.format("YYYY-MM"), "v": v})
    fc = ee.FeatureCollection(ee.List([m.strftime("%Y-%m-%d") for m in MONTHS]).map(f))
    return {p["properties"]["d"]: p["properties"].get("v") for p in fc.getInfo()["features"]}


buf = io.StringIO()
with ee.profilePrinting(buf):
    t, a = series("MODIS/061/MOD11A2"), series("MODIS/061/MYD11A2")
eecu = sum(float(l.split()[0]) for l in buf.getvalue().splitlines()
           if l.split() and l.split()[0].replace(".", "", 1).isdigit())
df = pd.DataFrame({"year": [m.year for m in MONTHS], "month": [m.month for m in MONTHS],
                   "terra_h": [t.get(f"{m:%Y-%m}") for m in MONTHS],
                   "aqua_h": [a.get(f"{m:%Y-%m}") for m in MONTHS]}).astype(float)
df[["year", "month"]] = df[["year", "month"]].astype(int)
df.to_csv(TAB / "M_aqua_viewtime.csv", index=False, float_format="%.3f")
y = df.groupby("year")[["terra_h", "aqua_h"]].mean()
lines = [f"Day_view_time (local solar h), Malatya polygon mean, LST-valid composites, April-October; "
         f"EECU used {eecu:.1f} s (ee.profilePrinting). 2002 = Jul-Oct only.",
         "year  terra_h  aqua_h", *[f"{i}  {r.terra_h:6.2f}  {r.aqua_h:6.2f}" for i, r in y.iterrows()]]
for s in ("terra_h", "aqua_h"):
    base = y.loc[2003:2020, s].mean()
    dev = (y.loc[2021:2026, s] - base).abs()
    lines.append(f"{s}: 2003-2020 mean {base:.3f} h; |deviation| 2021-2026: "
                 + ", ".join(f"{i} {v * 60:.0f} min" for i, v in dev.items()) + f"; max {dev.max() * 60:.0f} min")
txt = "\n".join(lines)
print(txt)
(TAB / "M_aqua_viewtime.txt").write_text(txt + "\n")
