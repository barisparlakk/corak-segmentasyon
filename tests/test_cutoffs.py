"""Scoring and cut-off tuning of the search and final model (s27_search.py) against s13_eval."""
import numpy as np

from conftest import load_defs
from s13_eval import metrics

D = load_defs("s27_search.py", ["fast_f1", "tune", "classify", "QGRID", "COMBOS"])


def test_fast_f1_equals_s13():
    rng = np.random.default_rng(1)
    for _ in range(300):
        n = int(rng.integers(3, 400))
        y, p = rng.integers(0, 4, n), rng.integers(0, 4, n)
        if rng.random() < 0.3:
            p[:] = rng.integers(0, 4)              # a constant prediction (classes absent from both are not scored)
        assert abs(D["fast_f1"](y, p) - metrics(y, p)["macro_F1"]) < 1e-12


def test_tune_recovers_known_cuts():
    rng = np.random.default_rng(0)
    s = rng.normal(size=20000)
    y = np.digitize(s + rng.normal(scale=0.05, size=s.size), [-1.0, -0.3, 0.5])
    c = D["tune"](s, y)
    assert np.all(np.diff(c) > 0)
    assert np.allclose(c, [-1.0, -0.3, 0.5], atol=0.15)


def test_tune_cuts_come_from_the_quantile_grid():
    rng = np.random.default_rng(2)
    s, y = rng.normal(size=3000), rng.integers(0, 4, 3000)
    grid = np.quantile(s, D["QGRID"])
    assert all(np.isclose(grid, c).any() for c in D["tune"](s, y))


def test_classify_puts_missing_scores_in_the_middle():
    s = np.array([-2.0, -1.0, 0.0, 1.0, np.nan])
    c = D["classify"](s, np.array([-1.5, -0.5, 0.5]))
    assert c.tolist()[:4] == [0, 1, 2, 3] and c[4] == np.digitize(np.nanmedian(s), [-1.5, -0.5, 0.5])
