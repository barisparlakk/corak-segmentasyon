"""Phase 2, V1 inputs: district polygons, district yields and district VHI / SPEI-3 (no Earth Engine).

Declared in docs/spec.md, section "Phase 2" and its addendum (29 Nov 2026).

1. District polygons: geoBoundaries TUR ADM2 (gbOpen, ODbL), downloaded once into data/validation/raw/.
   Districts are chosen by overlap with the province AOI (>= 50% of the district inside), not by
   name, because one name (Kale) also exists elsewhere. Names are mapped to TÜİK's district names.
2. Yields: TÜİK MEDAS kn=92, Bitkisel Üretim İstatistikleri, district level, exported as CSV
   (data/validation/raw/, kept local): totals on 29 Nov 2026, the Kuru/Sulu (dry/irrigated) table and
   apricot on 30 Nov 2026. Wheat = durum + other wheat, summed (area, production), yield = production /
   harvested area. Barley = "Arpa (Diğer)"; MEDAS has no malting-barley rows for Malatya.
   Apricot yield = production / fruit-bearing trees (kg per tree).
3. Satellite and climate predictors per district-year from the sample points (features.csv.gz):
   - rainfed cropland points (WorldCover 40, not irrigated_proxy): April-June (primary) and
     April-October (secondary)
   - tree points (WorldCover 10): April-May (apricot, descriptive)
   A point counts in a window if it has valid VHI in >= 2 of 3 months (Apr-Jun), 2 of 2 (Apr-May)
   or 4 of 7 (Apr-Oct, same rule as the seasonal maps). The district value is the mean of the
   point window means; a district-year needs >= 20 such points (spec). SPEI-3 is the mean over
   the same points' cells and months, so cells are weighted by cropland.

Output: data/validation/districts.geojson, district_predictors.csv, and (local only, TÜİK-derived)
        yields_district.csv, yields_apricot_district.csv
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

# ---- 2. yields from the MEDAS exports (pipe-separated, block layout with blank carried-forward labels)
FILES = {"total": RAW / "tuik_medas_kn92_malatya_ilce_bugday_arpa_2014_2025.csv",        # 29 Nov
         "kurusulu": RAW / "tuik_medas_kn92_malatya_ilce_kurusulu_bugday_arpa_2014_2025.csv",  # 30 Nov
         "apricot": RAW / "tuik_medas_kn92_malatya_ilce_kayisi_2014_2025.csv"}          # 30 Nov
MEASURES = {"Ekilen Alan": "sown_da", "Hasat Edilen Alan": "area_da", "Verim": "yield_kgda",
            "Üretim Miktarı": "prod_t", "Meyve Veren Yaşta Ağaç Sayısı": "bearing_trees",
            "Meyve Vermeyen Yaşta Ağaç Sayısı": "young_trees", "Toplu Meyveliklerin Alanı": "orchard_da"}
CROPS = {"Durum Buğdayı": "durum", "Buğday, Durum Buğdayı Hariç": "bread_wheat", "Arpa (Diğer)": "barley",
         "Kayısı": "apricot"}


def read_medas(path):
    rows = [r.rstrip("\n").split("|") for r in open(path, encoding="utf-8")]
    cols = [c.split("(")[1].split(")")[0] for c in rows[1][3:16]]
    recs, ind = [], None
    for r in rows[4:]:
        if len(r) < 16 or not r[2].strip():
            continue
        ind = r[1].strip() or ind
        for d, v in zip(cols, r[3:16]):
            recs.append({"indicator": ind, "year": int(r[2]), "district": d, "value": float(v) if v else np.nan})
    y = pd.DataFrame(recs)
    y["measure"] = y.indicator.str.extract("^(" + "|".join(MEASURES) + ") ve")[0].map(MEASURES)
    y["crop"] = y.indicator.str.extract(r"\((" + "|".join(map(lambda k: k.replace("(", r"\(").replace(")", r"\)"),
                                                               CROPS)) + r")\)")[0].map(CROPS)
    y["water"] = y.indicator.str.extract(r" ve (Kuru|Sulu) ve ")[0].map({"Kuru": "dry", "Sulu": "irrigated"})
    assert y.measure.notna().all() and y.crop.notna().all(), y[y.measure.isna() | y.crop.isna()].indicator.unique()
    return y


y = pd.concat([read_medas(FILES["total"]).assign(water="total"), read_medas(FILES["kurusulu"])], ignore_index=True)
assert set(y.district) == set(dist.district), (set(y.district) ^ set(dist.district))
w = y.pivot_table(index=["water", "district", "year", "crop"], columns="measure", values="value").reset_index()

# check 1: TÜİK's own yield column against production / area
chk = w.dropna(subset=["yield_kgda", "area_da", "prod_t"])
chk = chk[chk.area_da > 0]
dev = (chk.prod_t * 1000 / chk.area_da - chk.yield_kgda).abs()
print(f"\nyield check: |prod/area - TÜİK yield| median {dev.median():.1f}, 99th pct {dev.quantile(.99):.1f}, "
      f"max {dev.max():.1f} kg/da, n={len(chk)}")
# check 2: dry + irrigated (blank = 0) against the 29 Nov totals, per district, year and crop
ks = w[w.water != "total"].groupby(["district", "year", "crop"])[["area_da", "prod_t"]].sum(min_count=1)
tot = w[w.water == "total"].set_index(["district", "year", "crop"])[["area_da", "prod_t"]]
both = tot.join(ks, rsuffix="_ks", how="outer")
for m in ["area_da", "prod_t"]:
    diff = (both[m].fillna(0) - both[m + "_ks"].fillna(0)).abs()
    print(f"dry + irrigated vs total, {m}: {int((diff > 0.5).sum())} of {len(both)} district-year-crops differ, "
          f"max {diff.max():.0f}")

# wheat = durum + other wheat, per water regime; yield = summed production / summed harvested area
wheat = w[w.crop.isin(["durum", "bread_wheat"])].groupby(["water", "district", "year"])[
    ["sown_da", "area_da", "prod_t"]].sum(min_count=1).reset_index().assign(crop="wheat")
out = pd.concat([w[["water", "district", "year", "crop", "sown_da", "area_da", "prod_t"]], wheat], ignore_index=True)
out["yield_kgda"] = out.prod_t * 1000 / out.area_da.where(out.area_da > 0)
out = out.sort_values(["water", "crop", "district", "year"])
out.to_csv(VAL / "yields_district.csv", index=False)
print(out.groupby(["water", "crop"]).agg(n=("yield_kgda", "count"), mean_yield=("yield_kgda", "mean")).round(0))

# apricot: kg per bearing tree; check TÜİK's yield against production / bearing trees
a = read_medas(FILES["apricot"]).pivot_table(index=["district", "year"], columns="measure", values="value").reset_index()
a["yield_kg_tree"] = a.prod_t * 1000 / a.bearing_trees.where(a.bearing_trees > 0)
dev = (a.yield_kg_tree - a.yield_kgda).abs()  # MEDAS labels it Verim, unit kg per bearing tree
print(f"apricot check: |prod/trees - TÜİK yield| median {dev.median():.2f}, max {dev.max():.2f} kg/tree, n={dev.count()}")
a.rename(columns={"yield_kgda": "yield_kg_tree_tuik"}).to_csv(VAL / "yields_apricot_district.csv", index=False)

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
