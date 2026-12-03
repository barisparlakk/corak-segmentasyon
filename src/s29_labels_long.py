"""Phase 3, track A, step 1: SPEI-3 labels for 2000-2026 and the new test years.

No Earth Engine. spei3.nc already runs 1991-01 to 2026-09 with the 1991-2020 reference fixed,
so adding years changes no SPEI value. This script only writes the label table for more years
and applies the declared test-year rule (docs/spec.md, Phase 3), mirroring s05:

  eligible years: 2001-2013 (2000 has no satellite lags: MODIS starts Feb/Mar 2000);
  dry year: the eligible year with the lowest growing-season mean SPEI-3;
  near-normal year: among the other eligible years, the smallest |mean|, such that the pair
  together contains all four classes.
Class counts use the same basis as data/climate/class_counts_by_year.csv (s04 part E:
cells with frac_in >= 0.5, April-October), checked equal for 2014-2026.

Outputs: data/climate/labels_long_cell_month.csv (2000-2026, the 597 province cells),
         data/climate/class_counts_by_year_long.csv, data/climate/test_years_long.json
"""
import json

import numpy as np
import pandas as pd
import xarray as xr

from config import CLASS_NAMES, CLIMATE_DIR, SEASON_MONTHS, SPEI_CUTS

FIRST, LAST = 2000, 2026
ELIGIBLE = list(range(2001, 2014))

sp = xr.open_dataset(CLIMATE_DIR / "spei3.nc")
t = sp.time.to_index()
cells = pd.read_csv(CLIMATE_DIR / "cells_split.csv")          # 597 province cells, with split

# ---- labels per cell-month, same columns as s11's labels_cell_month.csv
sel = t.month.isin(SEASON_MONTHS) & (t.year >= FIRST) & (t.year <= LAST)
S = sp.spei3.values[sel][:, cells.iy, cells.ix]
lab = pd.DataFrame({
    "cell_id": np.tile(cells.cell_id.values, sel.sum()),
    "year": np.repeat(t.year[sel].values, len(cells)),
    "month": np.repeat(t.month[sel].values, len(cells)),
    "spei3": S.ravel(),
})
lab["cls"] = np.digitize(lab.spei3, SPEI_CUTS)
lab["label"] = lab.cls.map({0: "severe", 1: "moderate", 2: "mild", 3: "none"})
lab = lab.merge(cells[["cell_id", "split"]], on="cell_id")

old = pd.read_csv(CLIMATE_DIR / "labels_cell_month.csv")
chk = old.merge(lab, on=["cell_id", "year", "month"], suffixes=("_o", "_n"))
assert len(chk) == len(old), "every 2014+ label row must be in the long table"
assert np.allclose(chk.spei3_o, chk.spei3_n, equal_nan=True) and (chk.cls_o == chk.cls_n).all()
assert (chk.split_o == chk.split_n).all()
print(f"labels: {len(lab):,} rows {FIRST}-{LAST}; 2014+ rows equal labels_cell_month.csv ({len(old):,})")
lab.to_csv(CLIMATE_DIR / "labels_long_cell_month.csv", index=False)

# ---- class counts per year, s04 basis (frac_in >= 0.5)
allc = pd.read_csv(CLIMATE_DIR / "cells.csv")
prov = allc[allc.frac_in >= 0.5]
P = sp.spei3.values[:, prov.iy.values, prov.ix.values]
rows = []
for y in range(FIRST, LAST + 1):
    s = t.month.isin(SEASON_MONTHS) & (t.year == y)
    c = np.digitize(P[s], SPEI_CUTS).ravel()
    r = {CLASS_NAMES[3 - k]: int((c == k).sum()) for k in range(4)}
    r.update(year=y, mean_spei3=round(float(np.nanmean(P[s])), 2),
             jja_spei3=round(float(np.nanmean(P[s & t.month.isin([6, 7, 8])])), 2))
    rows.append(r)
tab = pd.DataFrame(rows)[["year", "mean_spei3", "jja_spei3"] + CLASS_NAMES]
ref = pd.read_csv(CLIMATE_DIR / "class_counts_by_year.csv")
assert tab[tab.year >= 2014].reset_index(drop=True).equals(ref), "2014+ counts must equal s04's table"
tab.to_csv(CLIMATE_DIR / "class_counts_by_year_long.csv", index=False)
print(tab.to_string(index=False))

# ---- declared test-year rule
e = tab[tab.year.isin(ELIGIBLE)].set_index("year")
dry = int(e.mean_spei3.idxmin())
assert (e.mean_spei3 == e.mean_spei3.min()).sum() == 1, "tie for the dry year"
rest = e.drop(dry)
cands = [y for y in rest.index
         if ((e.loc[[dry, y], CLASS_NAMES].sum()) > 0).all()]
assert cands, "no near-normal year completes the four classes"
absm = rest.loc[cands, "mean_spei3"].abs()
assert (absm == absm.min()).sum() == 1, "tie for the near-normal year"
normal = int(absm.idxmin())
pair = sorted([dry, normal])
cov = e.loc[pair, CLASS_NAMES].sum().to_dict()
print(f"Test years (rule): dry {dry} (mean {e.loc[dry, 'mean_spei3']}), "
      f"near-normal {normal} (mean {e.loc[normal, 'mean_spei3']}); classes {cov}")
(CLIMATE_DIR / "test_years_long.json").write_text(json.dumps(
    {"test_years": pair, "dry": dry, "near_normal": normal, "eligible": ELIGIBLE,
     "class_counts": {k: int(v) for k, v in cov.items()},
     "rule": "docs/spec.md Phase 3, track A: s05 mirror on 2001-2013"}, indent=2))
