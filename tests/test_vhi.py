"""The VHI formula and the minimum-years rule of the leave-one-year-out patch VHI (s26d_d3_model.vhi)."""
import numpy as np

from conftest import load_defs

D = load_defs("s26d_d3_model.py", ["vhi", "MIN_YEARS"])
vhi, MIN_YEARS = D["vhi"], D["MIN_YEARS"]


def stack(ndvi, lst):
    a = lambda v: np.array(v, np.float32)[None, :, None, None]      # [cells=1, years, 1, 1]
    return a(ndvi), a(lst)


def test_formula():
    ndvi, lst = stack([0.2, 0.4, 0.3, 0.5, 0.6, 0.35], [30, 25, 28, 22, 20, 26])
    ref = list(range(6))
    v = vhi(ndvi, lst, ref)[0, :, 0, 0]
    n, l = ndvi[0, :, 0, 0], lst[0, :, 0, 0]
    vci = 100 * (n - n.min()) / (n.max() - n.min())
    tci = 100 * (l.max() - l) / (l.max() - l.min())
    assert np.allclose(v, np.clip((vci + tci) / 2, 0, 100), atol=1e-4)
    assert v[np.argmin(n)] < v[np.argmax(n)]                          # greener and cooler = healthier


def test_minimum_years_rule():
    ndvi, lst = stack([0.2, 0.4, 0.3, 0.5, 0.6, 0.35], [30, 25, 28, 22, 20, 26])
    assert MIN_YEARS == 5
    assert np.isfinite(vhi(ndvi, lst, [0, 1, 2, 3, 4])).all()          # 5 reference years: defined
    assert np.isnan(vhi(ndvi, lst, [0, 1, 2, 3])).all()                # 4: undefined everywhere
    ndvi[0, 1] = np.nan                                                 # one missing among 5 -> 4 valid
    assert np.isnan(vhi(ndvi, lst, [0, 1, 2, 3, 4])).all()


def test_left_out_year_does_not_change_the_reference():
    ndvi, lst = stack([0.2, 0.4, 0.3, 0.5, 0.6, 0.35], [30, 25, 28, 22, 20, 26])
    ref = [1, 2, 3, 4, 5]                                               # year 0 left out
    v1 = vhi(ndvi, lst, ref)
    ndvi[0, 0], lst[0, 0] = 0.9, 5.0                                    # an extreme left-out year
    v2 = vhi(ndvi, lst, ref)
    assert np.allclose(v1[:, 1:], v2[:, 1:])                            # the other years are unchanged
    assert v2[0, 0, 0, 0] == 100                                        # and the left-out year is clipped
