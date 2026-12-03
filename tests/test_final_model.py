"""The frozen final model (outputs/models/final_model.*): reload, cut-offs, test predictions, allowed inputs."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from conftest import ROOT, load_defs, needs_data

M = ROOT / "outputs" / "models"
T = ROOT / "outputs" / "tables"
F = load_defs("s28_final_model.py", ["predict_score", "predict_class", "FORBIDDEN"])
MODEL = joblib.load(M / "final_model.joblib")
JS = json.loads((M / "final_model.json").read_text(encoding="utf-8"))


def test_json_and_joblib_agree():
    assert JS["config"] == MODEL["config"] == JS["selection"]["chosen"]
    assert np.allclose(JS["cuts"], MODEL["cuts"]) and np.all(np.diff(MODEL["cuts"]) > 0)
    assert JS["training_years"] == MODEL["training_years"]
    assert len(JS["code_commit"]) == 40


def test_trained_without_the_test_years():
    test_years = json.loads((ROOT / "data" / "climate" / "split.json").read_text())["test_years"]
    assert not set(test_years) & set(MODEL["training_years"]) and len(MODEL["training_years"]) == 11


def test_inputs_are_satellite_only():
    feats = JS["features"]
    assert feats and all(f.split("_")[0] in ("c", "p", "pp") for f in feats)
    assert not [f for f in feats if any(b in f.lower() for b in F["FORBIDDEN"])]
    allowed = {"VHI", "VCI", "TCI", "NDVI", "LST"}
    assert all(any(a in f for a in allowed) for f in feats)


def test_reload_reproduces_the_frozen_check_rows():
    c = MODEL["check"]
    assert np.allclose(F["predict_score"](MODEL, c["inputs"]), c["score"], atol=1e-12)
    assert (F["predict_class"](MODEL, c["inputs"]) == c["class"]).all()


def test_test_predictions_follow_the_frozen_cuts():
    p = pd.read_csv(T / "final_test_predictions.csv")
    assert len(p) == 14393 and "cls" not in p.columns and "spei3" not in p.columns
    assert (np.digitize(p.score, MODEL["cuts"]) == p.pred).all()


def test_product_follows_the_frozen_cuts():
    p = pd.read_csv(T / "final_model_predictions.csv.gz")
    far = np.min(np.abs(p.model_score.values[:, None] - np.asarray(MODEL["cuts"])[None]), 1) > 1e-4  # CSV rounding
    assert (np.digitize(p.model_score[far], MODEL["cuts"]) == p.model_class[far]).all()
    assert p.month.between(4, 10).all() and set(p.year) == set(range(2014, 2027))


@needs_data
def test_rebuilt_inputs_reproduce_the_test_predictions(monkeypatch):
    monkeypatch.setattr("sys.argv", ["s27_search.py", "lib"])
    import s27_search as S
    X = S.X[S.X.set != "train"].reset_index(drop=True)
    p = pd.read_csv(T / "final_test_predictions.csv")
    got = X[["cell_id", "year", "month"]].assign(score=F["predict_score"](MODEL, X), pred=F["predict_class"](MODEL, X))
    m = p.merge(got, on=["cell_id", "year", "month"], suffixes=("", "_new"), validate="1:1")
    assert len(m) == len(p)
    assert np.allclose(m.score, m.score_new, atol=1e-9) and (m.pred == m.pred_new).all()
