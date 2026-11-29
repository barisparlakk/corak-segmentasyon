"""Phase 2, V1 inputs: district polygons, district yields and district VHI / SPEI-3 (no Earth Engine).

Declared in docs/spec.md, section "Phase 2" and its addendum (29 Nov 2026).

1. District polygons: geoBoundaries TUR ADM2 (gbOpen, ODbL), downloaded once into data/validation/raw/.
   Districts are chosen by overlap with the province AOI (>= 50% of the district inside), not by
   name, because one name (Kale) also exists elsewhere. Names are mapped to TÜİK's district names.
2. Yields: TÜİK MEDAS kn=92, Bitkisel Üretim İstatistikleri, district level, exported as CSV on
   29 Nov 2026 (data/validation/raw/tuik_medas_kn92_*.csv). Wheat = durum + other wheat, summed
   (area, production), yield = production / harvested area. Barley = "Arpa (Diğer)"; MEDAS has no
   malting-barley rows for Malatya.
3. Satellite and climate predictors per district-year from the sample points (features.csv.gz):
   - rainfed cropland points (WorldCover 40, not irrigated_proxy): April-June (primary) and
     April-October (secondary)
   - tree points (WorldCover 10): April-May (apricot, descriptive)
   A point counts in a window if it has valid VHI in >= 2 of 3 months (Apr-Jun), 2 of 2 (Apr-May)
   or 4 of 7 (Apr-Oct, same rule as the seasonal maps). The district value is the mean of the
   point window means; a district-year needs >= 20 such points (spec). SPEI-3 is the mean over
   the same points' cells and months, so cells are weighted by cropland.

Output: data/validation/districts.geojson, yields_district.csv, district_predictors.csv
"""
import json
import urllib.request

import geopandas as gpd
import numpy as np
import pandas as pd

from config import AOI_GEOJSON, CLIMATE_DIR, DATA

VAL = DATA / "validation"
RAW = VAL / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# ---- 1. districts
gb = RAW / "geoBoundaries-TUR-ADM2.geojson"
if not gb.exists():
    meta = json.load(urllib.request.urlopen("https://www.geoboundaries.org/api/current/gbOpen/TUR/ADM2/"))
    urllib.request.urlretrieve(meta["gjDownloadURL"], gb)
    json.dump({k: meta[k] for k in ("boundaryID", "boundarySource", "boundaryLicense", "boundaryYear", "buildDate",
                                    "gjDownloadURL")}, open(RAW / "geoBoundaries-TUR-ADM2.meta.json", "w"), indent=1)

aoi = gpd.read_file(AOI_GEOJSON).to_crs(32637)
adm2 = gpd.read_file(gb).to_crs(32637)
adm2["share_in"] = adm2.intersection(aoi.geometry.union_all()).area / adm2.area
dist = adm2[adm2.share_in >= 0.5][["shapeName", "shapeID", "share_in", "geometry"]].copy()
TUIK = {"Akçadağ": "Akçadağ", "Arapgir": "Arapgir", "Arguvan": "Arguvan", "Battalgazi": "Battalgazi",
        "Darende": "Darende", "Doğanyol": "Doğanyol", "Doğanşehir": "Doğanşehir", "Hekimhan": "Hekimhan",
        "Kale": "Kale", "Kuluncak": "Kuluncak", "Pütürge": "Pütürge", "Yazıhan": "Yazıhan", "Yeşilyurt": "Yeşilyurt"}
dist["district"] = dist.shapeName.map(TUIK)
assert len(dist) == 13 and dist.district.notna().all(), dist[["shapeName", "share_in"]]
dist["area_km2"] = (dist.area / 1e6).round(1)
dist.to_crs(4326)[["district", "shapeID", "share_in", "area_km2", "geometry"]].to_file(
    VAL / "districts.geojson", driver="GeoJSON")
print(dist[["district", "share_in", "area_km2"]].sort_values("district").to_string(index=False))

# ---- 2. yields from the MEDAS export (pipe-separated, block layout with blank carried-forward labels)
src = sorted(RAW.glob("tuik_medas_kn92_*.csv"))[-1]
rows = [r.rstrip("\n").split("|") for r in open(src, encoding="utf-8")]
cols = [c.split("(")[1].split(")")[0] for c in rows[1][3:16]]
recs, ind = [], None
for r in rows[4:]:
    if len(r) < 16 or not r[2].strip():
        continue
    ind = r[1].strip() or ind
    for d, v in zip(cols, r[3:16]):
        recs.append({"indicator": ind, "year": int(r[2]), "district": d, "value": float(v) if v else np.nan})
y = pd.DataFrame(recs)
y["measure"] = y.indicator.str.extract(r"^(Hasat Edilen Alan|Verim|Üretim Miktarı)")[0].map(
    {"Hasat Edilen Alan": "area_da", "Verim": "yield_kgda", "Üretim Miktarı": "prod_t"})
y["crop"] = y.indicator.str.extract(r"\((Durum Buğdayı|Buğday, Durum Buğdayı Hariç|Arpa \(Diğer\))")[0].map(
    {"Durum Buğdayı": "durum", "Buğday, Durum Buğdayı Hariç": "bread_wheat", "Arpa (Diğer)": "barley"})
assert y.measure.notna().all() and y.crop.notna().all()
w = y.pivot_table(index=["district", "year", "crop"], columns="measure", values="value").reset_index()
wheat = w[w["crop"].isin(["durum", "bread_wheat"])].groupby(["district", "year"])[["area_da", "prod_t"]].sum(
    min_count=1).reset_index().assign(crop="wheat")
assert set(y.district) == set(dist.district), (set(y.district) ^ set(dist.district))
out = pd.concat([w[["district", "year", "crop", "area_da", "prod_t"]], wheat], ignore_index=True)
out["yield_kgda"] = out.prod_t * 1000 / out.area_da
# check: TÜİK's own yield column against production / area for the published products
chk = w.dropna(subset=["yield_kgda", "area_da", "prod_t"])
dev = (chk.prod_t * 1000 / chk.area_da - chk.yield_kgda).abs()
print(f"\nyield check: |prod/area - TÜİK yield| median {dev.median():.1f}, max {dev.max():.1f} kg/da, n={len(chk)}")
out.sort_values(["crop", "district", "year"]).to_csv(VAL / "yields_district.csv", index=False)
print(out.groupby("crop").agg(n=("yield_kgda", "count"), mean_yield=("yield_kgda", "mean")).round(0))

# ---- 3. district predictors from the sample points
pts = pd.read_csv(DATA / "points" / "points_flags.csv")
gp = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.x, pts.y), crs=32637)
gp = gpd.sjoin(gp, dist[["district", "geometry"]], how="left", predicate="within")
pts["district"] = gp.district.values
pts["group"] = np.select([(pts.lc == 40) & ~pts.irrigated_proxy, pts.lc == 10], ["crop_rainfed", "tree"], "other")
print("\npoints per district and group:")
print(pd.crosstab(pts.district, pts.group).to_string())

f = pd.read_csv(DATA / "features" / "features.csv.gz", usecols=["pid", "year", "month", "VHI_clip"])
lab = pd.read_csv(CLIMATE_DIR / "labels_cell_month.csv", usecols=["cell_id", "year", "month", "spei3"])
f = f.merge(pts[["pid", "cell_id", "district", "group"]], on="pid")
f = f[f.group != "other"].merge(lab, on=["cell_id", "year", "month"], how="left")

WINDOWS = {"AprJun": ([4, 5, 6], 2, "crop_rainfed"), "AprOct": (list(range(4, 11)), 4, "crop_rainfed"),
           "AprMay": ([4, 5], 2, "tree")}
res = []
for name, (months, need, group) in WINDOWS.items():
    s = f[(f.group == group) & f.month.isin(months)]
    pm = s.groupby(["district", "year", "pid"]).agg(vhi=("VHI_clip", "mean"), nvalid=("VHI_clip", "count"),
                                                    spei3=("spei3", "mean")).reset_index()
    pm = pm[pm.nvalid >= need]
    d = pm.groupby(["district", "year"]).agg(n_points=("pid", "size"), vhi=("vhi", "mean"),
                                             spei3=("spei3", "mean")).reset_index()
    d[["window", "group"]] = name, group
    d.loc[d.n_points < 20, ["vhi", "spei3"]] = np.nan
    res.append(d)
pred = pd.concat(res, ignore_index=True)
pred.to_csv(VAL / "district_predictors.csv", index=False)
print("\ndistrict-years with >= 20 points:", pred.dropna().groupby("window").size().to_dict(),
      "| years", pred.year.min(), "-", pred.year.max())
