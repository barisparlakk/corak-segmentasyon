"""Track A round 2: always-none and calendar references on the 2004 + 2010 test sets (declared in docs/spec.md,
"Track A round 2: test reading rule", before the test). Labels only; uses the same scored rows as s36 test
(MB_test_predictions.csv). Calendar = majority class per calendar month over the 19 training years' scored rows."""
import pandas as pd

from config import ROOT
from s13_eval import metrics

TAB = ROOT / "outputs" / "tables"
OUT = TAB / "MB_test_refs.csv"
assert not OUT.exists(), "already written"
P = pd.read_csv(TAB / "MB_test_predictions.csv")
L = pd.read_csv(ROOT / "data" / "climate" / "labels_long_cell_month.csv")
P = P.merge(L[["cell_id", "year", "month", "cls"]], on=["cell_id", "year", "month"], how="left")
assert P.cls.notna().all()
c = pd.read_csv(ROOT / "data" / "modis" / "cmv_all.csv.gz", usecols=["cell_id", "year", "month", "n_all"])
yrs = [y for y in range(2001, 2022) if y not in (2004, 2010)]
tr = L[L.year.isin(yrs) & (L.split == "train")].merge(c, on=["cell_id", "year", "month"])
tr = tr[tr.n_all >= 20]
cal = tr.groupby("month").cls.agg(lambda s: s.value_counts().idxmax())
rows = []
for s, g in P.groupby("set"):
    for name, pred in [("MODIS MB5 (check)", g.pred.values), ("always none", [3] * len(g)),
                       ("calendar", g.month.map(cal).values)]:
        m = metrics(g.cls.values.astype(int), pd.Series(pred).astype(int).values)
        rows.append({"set": s, "method": name, "n": len(g), "macro_F1": round(m["macro_F1"], 3),
                     "QWK": round(m["QWK"], 3)})
R = pd.DataFrame(rows)
R.to_csv(OUT, index=False)
print("calendar classes by month:", cal.to_dict())
print(R.to_string(index=False))
