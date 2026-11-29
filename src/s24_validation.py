"""Phase 2, V1: VHI against district crop yields.

Declared in docs/spec.md, "Phase 2" (V1), its addendum, and "Exports and V1 mechanics fixed on Mon 30 Nov,
before any correlation". Inputs come from s23_validation_data.py.

Primary: dry (kuru) wheat, April-June, Pearson r. Everything else is secondary, non-primary or exploratory,
labelled as such in the output.

Usage: python s24_validation.py selftest   -> checks the statistics on synthetic data with known answers
       python s24_validation.py            -> runs V1 once on the real data

Outputs: outputs/tables/validation_V1.csv and .txt (correlations only)
         outputs/tables/validation_V1_district_years.csv (per district-year anomalies; TÜİK-derived, local only)
"""
import sys

import numpy as np
import pandas as pd

from config import DATA, ROOT

VAL = DATA / "validation"
TAB = ROOT / "outputs" / "tables"
YEARS = list(range(2014, 2026))
N_BOOT, SEED = 2000, 0


# ---------------------------------------------------------------- statistics (spec: "V1 statistics, stated exactly")
def detrend(df, col):
    """Per district OLS trend over its years; anomaly = (y - trend) / trend * 100. Districts with < 8 years dropped."""
    out = []
    for _, g in df.dropna(subset=[col]).groupby("district"):
        if len(g) < 8:
            continue
        tr = np.polyval(np.polyfit(g.year, g[col], 1), g.year)
        out.append(g.assign(trend=tr, anom=(g[col] - tr) / tr * 100))
    return pd.concat(out) if out else pd.DataFrame(columns=list(df.columns) + ["trend", "anom"])


def zscore(df, cols):
    df = df.copy()
    for c in cols:
        g = df.groupby("district")[c]
        df[c + "_z"] = (df[c] - g.transform("mean")) / g.transform("std")
    return df


def _r(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _resid(y, x):
    return y - np.polyval(np.polyfit(x, y, 1), x)


def stats(a, v, s):
    """a = yield anomaly, v = VHI z, s = SPEI-3 z (same rows)."""
    r_v, r_s = _r(a, v), _r(a, s)
    rank = lambda x: pd.Series(x).rank().to_numpy()
    part = _r(_resid(a, s), _resid(v, s)) if np.std(s) > 0 else np.nan
    return {"r_vhi": r_v, "r_spei": r_s, "rho_vhi": _r(rank(a), rank(v)), "rho_spei": _r(rank(a), rank(s)),
            "partial_vhi_given_spei": part, "diff_vhi_minus_spei": r_v - r_s}


def bootstrap(df, a="anom", v="vhi_z", s="spei3_z"):
    """Resample years with replacement, keeping all district-years of a year together; percentile 95% intervals."""
    by_year = {y: g[[a, v, s]].to_numpy() for y, g in df.groupby("year")}
    years = sorted(by_year)
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(N_BOOT):
        m = np.vstack([by_year[y] for y in rng.choice(years, len(years))])
        draws.append(stats(m[:, 0], m[:, 1], m[:, 2]))
    d = pd.DataFrame(draws)
    point = stats(df[a].to_numpy(), df[v].to_numpy(), df[s].to_numpy())
    res = {}
    for k, val in point.items():
        x = d[k].dropna()
        res.update({k: val, k + "_lo": x.quantile(0.025), k + "_hi": x.quantile(0.975), k + "_ndrop": N_BOOT - len(x)})
    return res


def readings(r):
    out = {"tracks": bool(r["r_vhi"] > 0 and r["r_vhi_lo"] > 0),
           "independent_of_spei": bool(r["partial_vhi_given_spei"] > 0 and r["partial_vhi_given_spei_lo"] > 0)}
    lo, hi = r["diff_vhi_minus_spei_lo"], r["diff_vhi_minus_spei_hi"]
    out["vs_spei"] = "better" if lo > 0 else "at least as good" if lo > -0.10 else "worse" if hi < 0 else "inconclusive"
    return out


def analyse(yields, pred, crop, water, window, ycol="yield_kgda"):
    y = yields[(yields.crop == crop) & (yields.water == water) & yields.year.isin(YEARS)][["district", "year", ycol]]
    y = detrend(y, ycol)
    p = pred[(pred.window == window) & pred.year.isin(YEARS)].dropna(subset=["vhi", "spei3"])
    p = zscore(p, ["vhi", "spei3"])
    df = y.merge(p[["district", "year", "n_points", "vhi", "spei3", "vhi_z", "spei3_z"]], on=["district", "year"])
    df = df.dropna(subset=["anom", "vhi_z", "spei3_z"])
    res = {"crop": crop, "water": water, "window": window, "yield": ycol, "n": len(df),
           "n_districts": df.district.nunique(), "n_years": df.year.nunique()}
    res.update(bootstrap(df))
    return res, df


# ---------------------------------------------------------------- self-test on synthetic data
def selftest():
    rng = np.random.default_rng(1)
    rows = []
    for d in range(10):
        for yr in YEARS:
            s = rng.normal()
            v = 0.6 * s + 0.8 * rng.normal()
            rows.append({"district": f"d{d}", "year": yr, "spei3": s, "vhi": v, "noise": rng.normal()})
    df = zscore(pd.DataFrame(rows), ["vhi", "spei3"])
    # 1. anomaly identical to VHI z -> r = 1, partial = 1, CI degenerate at 1
    r = bootstrap(df.assign(anom=df.vhi_z))
    assert abs(r["r_vhi"] - 1) < 1e-9 and abs(r["partial_vhi_given_spei"] - 1) < 1e-9 and r["r_vhi_lo"] > 0.999
    # 2. anomaly = pure noise -> the 95% interval covers 0 in about 95% of 40 independent datasets
    cover = 0
    for _ in range(40):
        r = bootstrap(df.assign(anom=rng.normal(size=len(df))))
        cover += r["r_vhi_lo"] < 0 < r["r_vhi_hi"]
    print(f"noise coverage of r = 0: {cover}/40")
    assert cover >= 34, cover
    # 3. partial r by residuals equals the closed form
    a = 2 * df.spei3_z + 0.3 * df.vhi_z + rng.normal(size=len(df))
    st = stats(a.to_numpy(), df.vhi_z.to_numpy(), df.spei3_z.to_numpy())
    rav, ras, rvs = st["r_vhi"], st["r_spei"], _r(df.vhi_z, df.spei3_z)
    closed = (rav - ras * rvs) / np.sqrt((1 - ras ** 2) * (1 - rvs ** 2))
    assert abs(st["partial_vhi_given_spei"] - closed) < 1e-9
    # 4. anomaly driven only by SPEI -> partial near 0
    r = bootstrap(df.assign(anom=df.spei3_z + 0.1 * df.noise))
    assert abs(r["partial_vhi_given_spei"]) < 0.25 and r["diff_vhi_minus_spei"] < 0, r
    # 5. detrend: a pure linear series gives zero anomaly; short series dropped
    t = pd.DataFrame({"district": ["a"] * 12 + ["b"] * 5, "year": YEARS + YEARS[:5],
                      "y": [100 + 5 * i for i in range(12)] + [1, 2, 3, 4, 5]})
    dt = detrend(t, "y")
    assert set(dt.district) == {"a"} and dt.anom.abs().max() < 1e-9
    # 6. year-block bootstrap: a year-level effect shared by all districts gives a wide interval
    eff = {yr: rng.normal() for yr in YEARS}
    df2 = df.assign(anom=df.year.map(eff) + 0.1 * df.noise, vhi_z=df.year.map(eff) + 0.1 * rng.normal(size=len(df)))
    r = bootstrap(df2)
    assert r["r_vhi"] > 0.9
    print("selftest passed")


# ---------------------------------------------------------------- the one real run
def main():
    yields = pd.read_csv(VAL / "yields_district.csv")
    yields["yield_sown_kgda"] = yields.prod_t * 1000 / yields.sown_da.where(yields.sown_da > 0)
    pred = pd.read_csv(VAL / "district_predictors.csv")

    plan = [("wheat", "dry", "AprJun", "yield_kgda", "PRIMARY"),
            ("barley", "dry", "AprJun", "yield_kgda", "secondary"),
            ("wheat", "total", "AprJun", "yield_kgda", "non-primary (dry + irrigated)"),
            ("barley", "total", "AprJun", "yield_kgda", "non-primary (dry + irrigated)"),
            ("wheat", "dry", "AprOct", "yield_kgda", "secondary window, no claim"),
            ("barley", "dry", "AprOct", "yield_kgda", "secondary window, no claim"),
            ("wheat", "dry", "AprJun", "yield_sown_kgda", "exploratory (production / sown area)"),
            ("barley", "dry", "AprJun", "yield_sown_kgda", "exploratory (production / sown area)")]
    res, rows = [], []
    for crop, water, window, ycol, role in plan:
        r, df = analyse(yields, pred, crop, water, window, ycol)
        r["role"] = role
        if role in ("PRIMARY", "secondary"):  # declared outcomes apply to dry wheat and dry barley, April-June only
            r.update(readings(r))
        res.append(r)
        rows.append(df.assign(crop=crop, water=water, window=window, yield_col=ycol))

    # apricot, descriptive: April-May VHI at tree points, kg per bearing tree; with and without the frost years
    apr = pd.read_csv(VAL / "yields_apricot_district.csv").assign(crop="apricot", water="total")
    for label, yrs in [("with frost years", YEARS), ("without 2014, 2025", [y for y in YEARS if y not in (2014, 2025)])]:
        a = apr[apr.year.isin(yrs)]
        r, df = analyse(a, pred[pred.year.isin(yrs)], "apricot", "total", "AprMay", "yield_kg_tree")
        r["role"] = f"descriptive, no claim ({label})"
        res.append(r)
        rows.append(df.assign(crop="apricot", water="total", window="AprMay", yield_col=f"yield_kg_tree {label}"))

    out = pd.DataFrame(res)
    TAB.mkdir(parents=True, exist_ok=True)
    out.to_csv(TAB / "validation_V1.csv", index=False)
    pd.concat(rows).to_csv(TAB / "validation_V1_district_years.csv", index=False)

    f = lambda r, k: f"{r[k]:+.2f} [{r[k + '_lo']:+.2f}, {r[k + '_hi']:+.2f}]"
    lines = ["V1: VHI against district yields (Pearson r, 95% year-block bootstrap, 2000 draws, seed 0)", ""]
    for _, r in out.iterrows():
        lines += [f"{r.crop} {r.water} {r.window} {r['yield']}  [{r.role}]  n={r.n} ({r.n_districts} districts x "
                  f"{r.n_years} years)",
                  f"  r(VHI, yield anomaly)   {f(r, 'r_vhi')}   Spearman {r.rho_vhi:+.2f}",
                  f"  r(SPEI-3, yield anomaly) {f(r, 'r_spei')}   Spearman {r.rho_spei:+.2f}",
                  f"  partial r(VHI | SPEI-3) {f(r, 'partial_vhi_given_spei')}",
                  f"  r_VHI - r_SPEI          {f(r, 'diff_vhi_minus_spei')}"]
        if r.role in ("PRIMARY", "secondary"):
            lines.append(f"  readings: tracks yield = {r.tracks}; vs SPEI-3 = {r.vs_spei}; "
                         f"independent of SPEI-3 = {r.independent_of_spei}")
        nd = {k: int(r[k]) for k in out.columns if k.endswith("_ndrop") and r[k] > 0}
        if nd:
            lines.append(f"  dropped bootstrap draws: {nd}")
        lines.append("")
    txt = "\n".join(lines)
    (TAB / "validation_V1.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    selftest()
    if not (len(sys.argv) > 1 and sys.argv[1] == "selftest"):
        main()
