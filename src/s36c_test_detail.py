"""Track A round 2, after the single test: DESCRIPTIVE detail declared in the reading rule (per-month accuracy) plus
per-year reference scores. Nothing is refitted: MB5 classes come from MB_test_predictions.csv; the VHI Kogan and VHI
tuned (15/25/40, the cut-offs s36 test tuned on the 19 training years) classes are rebuilt from the sub-pixel VHI
with s35.vci_classes, and the pooled numbers are checked against MB_test_scores.csv."""
import sys

import numpy as np
import pandas as pd

_argv = list(sys.argv)
sys.argv = [sys.argv[0], "lib"]
import s36_modis_vhi_search as B
sys.argv = _argv
from s13_eval import metrics

TAB = B.TAB
OUT = TAB / "MB_test_detail.txt"
assert not OUT.exists(), "already written"
P = pd.read_csv(TAB / "MB_test_predictions.csv")
lab = B.A.load_labels(B.TEST_YEARS)
cm = P.merge(lab[B.KEYS + ["cls"]], on=B.KEYS, how="left", validate="1:1")
cm["cls"] = cm.cls.astype(int)
Cs = B.vhi_cum(cm[B.KEYS])
cm["kogan"] = B.A.vci_classes(Cs, (20, 30, 40))
cm["tuned"] = B.A.vci_classes(Cs, (15, 25, 40))
cm["none"] = 3
cm["calendar"] = 3                                     # s36b: the training-year majority is "none" in every month
S = pd.read_csv(TAB / "MB_test_scores.csv")
for s_ in ("temporal test", "strict test"):
    d = cm[cm.set == s_]
    for col, name in (("kogan", "MODIS VHI Kogan 20/30/40"), ("tuned", "MODIS VHI tuned (15, 25, 40)")):
        ref = S[(S.set == s_) & (S.method == name)].macro_F1.iloc[0]
        assert abs(metrics(d.cls.values, d[col].values)["macro_F1"] - ref) < 1e-9, (s_, name)
L = ["DESCRIPTIVE, added after the single test (docs/spec.md Track A round 2 reading rule: per-month accuracy; "
     "per-year references). Nothing refitted; pooled VHI reference numbers re-derived and equal to MB_test_scores.csv.", ""]
rows = []
for (y, s_), d in cm.groupby(["year", "set"]):
    r = {"year": y, "set": s_, "n": len(d)}
    for col in ("pred", "kogan", "tuned", "none"):
        r[col] = round(metrics(d.cls.values, d[col].values)["macro_F1"], 3)
    rows.append(r)
Y = pd.DataFrame(rows).rename(columns={"pred": "MB5", "kogan": "VHI_Kogan", "tuned": "VHI_tuned", "none": "always_none"})
Y["MB5_above_all"] = Y.MB5 > Y[["VHI_Kogan", "VHI_tuned", "always_none"]].max(axis=1)
L += ["Macro F1 per year and set:", Y.to_string(index=False), ""]
M = []
for (y, m, s_), d in cm.groupby(["year", "month", "set"]):
    M.append({"year": y, "month": m, "set": s_, "n": len(d), "true_modal": int(d.cls.mode().iloc[0]),
              "MB5_modal": int(d.pred.mode().iloc[0]), "acc_MB5": round((d.cls == d.pred).mean(), 3),
              "acc_Kogan": round((d.cls == d.kogan).mean(), 3), "acc_tuned": round((d.cls == d.tuned).mean(), 3),
              "acc_none": round((d.cls == 3).mean(), 3)})
M = pd.DataFrame(M)
L += ["Per month (classes: 0 severe, 1 moderate, 2 mild, 3 none; modal = most common class among the cells):",
      M.to_string(index=False), "",
      "Confusion, temporal set (rows true 0..3, columns MB5 0..3):",
      pd.crosstab(cm[cm.set == "temporal test"].cls, cm[cm.set == "temporal test"].pred).to_string()]
txt = "\n".join(L) + "\n"
pd.concat([Y.assign(table="year"), M.assign(table="month")]).to_csv(TAB / "MB_test_detail.csv", index=False)
OUT.write_text(txt)
print(txt)
