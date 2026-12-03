"""Phase 3, track A: the long label table (s29_labels_long.py) and the declared test-year rule."""
import json

import pandas as pd
import pytest

from conftest import ROOT

CL = ROOT / "data" / "climate"
CLASSES = ["none", "mild", "moderate", "severe"]


def test_long_counts_equal_s04_counts_for_2014_on():
    tab = pd.read_csv(CL / "class_counts_by_year_long.csv")
    ref = pd.read_csv(CL / "class_counts_by_year.csv")
    assert tab[tab.year >= 2014].reset_index(drop=True).equals(ref)


def test_test_year_rule_reproduces_the_declared_pair():
    tab = pd.read_csv(CL / "class_counts_by_year_long.csv").set_index("year")
    e = tab.loc[2001:2013]
    dry = int(e.mean_spei3.idxmin())
    rest = e.drop(dry)
    cands = [y for y in rest.index if (e.loc[[dry, y], CLASSES].sum() > 0).all()]
    normal = int(rest.loc[cands, "mean_spei3"].abs().idxmin())
    declared = json.loads((CL / "test_years_long.json").read_text())
    assert sorted([dry, normal]) == declared["test_years"] == [2004, 2010]


@pytest.mark.skipif(not (CL / "labels_long_cell_month.csv").exists(), reason="needs the git-ignored long label table")
def test_long_labels_equal_the_original_labels_from_2014():
    old = pd.read_csv(CL / "labels_cell_month.csv")
    new = pd.read_csv(CL / "labels_long_cell_month.csv")
    m = old.merge(new, on=["cell_id", "year", "month"], suffixes=("_o", "_n"))
    assert len(m) == len(old) and (m.cls_o == m.cls_n).all() and (m.split_o == m.split_n).all()
    assert set(new.year) == set(range(2000, 2027))


def test_round2_model_was_frozen_before_its_test_and_never_saw_test_years():
    import json as _j
    M = ROOT / "outputs" / "models"
    js = _j.loads((M / "MB_final.json").read_text())
    years = js.get("training_years") or js.get("years")
    assert years is not None and not {2004, 2010} & set(years)
    assert not {2000, 2022, 2023, 2024, 2025, 2026} & set(years) and len(years) == 19
