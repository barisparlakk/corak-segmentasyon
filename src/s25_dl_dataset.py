"""Phase 2, deep learning, step 1: sequences and samples for D1 (per-pixel GRU) and D2 (per-cell GRU).

Mechanics: docs/spec.md, "D1/D2 dataset and training mechanics, fixed Thu 3 Dec before any deep-learning code ran".
Builds data only; nothing is trained here, and no label enters an input.

  - steps: March .. October (step = month - 3). The March step holds April's `_lag1` values (the five `_z`),
    because `_lag1` in April carries March for 58% of pixels and C1 had that information.
  - D1: one sequence per pixel-year (8 step inputs) plus static elevation and land cover.
    Samples = the s13 rows (valid VHI, labelled, non-buffer); `fit` marks s15's capped fit rows exactly.
  - D2: one sequence per cell-year (p10/p50/p90 of NDVI_z, LST_TOA_z, VCI, TCI, and the valid share).
    Samples = cell-months with >= MIN_PIX valid pixels, i.e. the cell-months s13 scores.
  - raw values are stored with NaN for missing; scaling, clipping and fill happen per fold in s26.

Checks (asserted): the four reference rules recomputed from the sample table equal A_v2_cv_folds.csv in every
fold; D2's cell-months equal n_cell_months in baseline_scores.csv per set; step t-1 equals `_lag1` at t;
spot-check of 2000 samples against the raw rows; no sample in October 2026.

Output: data/dl/corak_dl.npz (gitignored), outputs/tables/dl_dataset_check.txt
"""
import itertools
import time

import numpy as np
import pandas as pd

from config import CLIMATE_DIR, DATA, ROOT
from s13_eval import MIN_PIX, SETS, load_rows, majority, metrics, vote

OUT, TAB = DATA / "dl", ROOT / "outputs" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
SEED, CAP = 0, 12                                   # as s15
ZV = ["NDVI_z", "EVI_z", "SAVI_z", "NDMI_z", "LST_TOA_z"]
SEQ = ZV + ["VCI", "TCI", "VHI_clip"]               # D1 step inputs
LAG = [f"{v}_lag1" for v in ZV]                     # April's _lag1 = March
LC = [10, 20, 30, 40]
D2V = ["NDVI_z", "LST_TOA_z", "VCI", "TCI"]
Q = [0.1, 0.5, 0.9]
NSTEP = 8                                           # March .. October
t0 = time.time()
L = ["D1/D2 dataset checks (s25_dl_dataset.py)", ""]

# ---- s13 rows and s15's fit rows (same code path and seed as s15_models.py)
rows = load_rows("spei3")
train = rows[rows.set == "train"]
rng = np.random.default_rng(SEED)
fit_all = (train.assign(r=rng.random(len(train))).sort_values("r")
           .groupby(["cell_id", "year", "month"]).head(CAP).sort_index())
rows["fit"] = rows.index.isin(fit_all.index)

# ---- pixel universe: fixed points in labelled, non-buffer cells
lab = pd.read_csv(CLIMATE_DIR / "labels_cell_month.csv", usecols=["cell_id", "split"]).drop_duplicates("cell_id")
pts = pd.read_csv(DATA / "points" / "points_flags.csv")[["pid", "cell_id", "lc", "elev"]]
pts = pts.merge(lab, on="cell_id")
pts = pts[pts.split != "buffer"].reset_index(drop=True)
f = pd.read_csv(DATA / "features" / "features.csv.gz", usecols=["pid", "year", "month", "VHI"] + SEQ + LAG)
f = f[f.pid.isin(pts.pid)]

# ---- D1 sequences, one per pixel-year
py = f[["pid", "year"]].drop_duplicates().sort_values(["pid", "year"]).reset_index(drop=True)
py = py.merge(pts[["pid", "cell_id", "lc", "elev"]], on="pid", how="left")
py_idx = pd.Series(np.arange(len(py)), index=pd.MultiIndex.from_frame(py[["pid", "year"]]))
Xp = np.full((len(py), NSTEP, len(SEQ)), np.nan, np.float32)
ok = f.VHI.notna()
fi = py_idx.loc[pd.MultiIndex.from_frame(f[["pid", "year"]])].values
Xp[fi[ok], f.month.values[ok] - 3] = f.loc[ok, SEQ].values
apr = (f.month == 4).values
Xp[fi[apr], 0, :len(ZV)] = f.loc[apr, LAG].values
part = np.isnan(Xp[:, 0, :len(ZV)]).any(1) & ~np.isnan(Xp[:, 0, :len(ZV)]).all(1)
Xp[part, 0] = np.nan                                 # a March step with only some of the five values is missing
L.append(f"March steps with only some of the five _lag1 values, set missing: {part.sum()}")
vp =~np.isnan(Xp[:, :, 0])                          # a step is valid when NDVI_z (any input) is present
assert np.array_equal(vp[:, 1:], ~np.isnan(Xp[:, 1:, -1])), "valid steps differ between inputs"
assert np.array_equal(np.isnan(Xp[:, 0, :len(ZV)]), np.repeat(~vp[:, :1], len(ZV), 1)), "partial March step"
lc_idx = np.searchsorted(LC, py.lc.values)
assert np.array_equal(np.array(LC)[lc_idx], py.lc.values), "unexpected land cover class"

s1 = rows[["pid", "year", "month", "cell_id", "cls", "spei3", "set", "fit", "VHI_clip"]].copy()
s1["py"] = py_idx.loc[pd.MultiIndex.from_frame(s1[["pid", "year"]])].values
s1["step"] = s1.month - 3
assert vp[s1.py, s1.step].all(), "a sample's own step is missing"
assert not ((s1.year == 2026) & (s1.month == 10)).any(), "October 2026 has no label"
L.append(f"D1: {len(py)} pixel-years ({py.pid.nunique()} pixels x {py.year.nunique()} years), {len(s1)} samples, "
         f"fit rows {int(s1.fit.sum())}; valid steps {vp[:, 1:].mean():.1%} (April-October), March {vp[:, 0].mean():.1%}")

# step t-1 equals _lag1 at t, wherever both exist (months 5-10; April by construction)
g = f[(f.month >= 5) & f[LAG[0]].notna()]
gi = py_idx.loc[pd.MultiIndex.from_frame(g[["pid", "year"]])].values
prev = Xp[gi, g.month.values - 4, :len(ZV)]
both = ~np.isnan(prev[:, 0])
d = np.abs(prev[both] - g[LAG].values[both]).max()
assert d < 1e-5 and both.all(), (d, both.mean())
L.append(f"step t-1 vs _lag1 at t (May-October): {both.sum()} pixel-months, max |diff| {d:.1e}")

# spot-check samples against the raw rows
rs = np.random.default_rng(1).choice(len(s1), 2000, replace=False)
raw = f.set_index(["pid", "year", "month"]).sort_index()
for k in rs:
    r = s1.iloc[k]
    for m in range(4, r.month + 1):
        v = raw.loc[(r.pid, r.year, m), SEQ].values.astype(np.float32)
        assert np.allclose(Xp[r.py, m - 3], v, equal_nan=True), (r.pid, r.year, m)
    v = raw.loc[(r.pid, r.year, 4), LAG].values.astype(np.float32)
    assert np.allclose(Xp[r.py, 0, :len(ZV)], v, equal_nan=True)
L.append("spot-check: 2000 samples, every step up to t equals the raw rows")

# ---- D2 sequences, one per cell-year
ntot = pts.groupby("cell_id").size()
cy = py[["cell_id", "year"]].drop_duplicates().sort_values(["cell_id", "year"]).reset_index(drop=True)
cy_idx = pd.Series(np.arange(len(cy)), index=pd.MultiIndex.from_frame(cy))
fc = f.merge(pts[["pid", "cell_id"]], on="pid")
Xc = np.full((len(cy), NSTEP, len(D2V) * len(Q) + 1), np.nan, np.float32)


def fill_d2(sub, cols, step_of, slots):
    """Percentiles of `cols` per cell-year-month into the given feature slots, plus the valid share."""
    gq = sub.groupby(["cell_id", "year", "month"])[cols].quantile(Q).unstack()     # columns (var, q)
    n = sub.groupby(["cell_id", "year", "month"]).size().reindex(gq.index)
    ci = cy_idx.loc[pd.MultiIndex.from_arrays([gq.index.get_level_values(0), gq.index.get_level_values(1)])].values
    st = step_of(gq.index.get_level_values(2).values)
    Xc[ci[:, None], st[:, None], np.array(slots)[None, :]] = gq[[(c, q) for c in cols for q in Q]].values
    Xc[ci, st, -1] = n.values / ntot.loc[gq.index.get_level_values(0)].values
    return n


nval = fill_d2(fc[fc.VHI.notna()], D2V, lambda m: m - 3, list(range(len(D2V) * len(Q))))
mar = fc[(fc.month == 4) & fc[LAG].notna().all(axis=1)].rename(columns={"NDVI_z_lag1": "mNDVI", "LST_TOA_z_lag1": "mLST"})
fill_d2(mar, ["mNDVI", "mLST"], lambda m: m - 4, [0, 1, 2, 3, 4, 5])               # March: NDVI_z, LST_TOA_z slots
vc = ~np.isnan(Xc[:, :, -1])

cm_ref = majority(rows.assign(p=3), "p")               # the cell-months s13 scores
s2 = nval[nval >= MIN_PIX].rename("npix").reset_index()
s2 = s2.merge(cm_ref[["cell_id", "year", "month", "cls", "spei3", "set"]], on=["cell_id", "year", "month"])
assert len(s2) == len(cm_ref), (len(s2), len(cm_ref))
s2["cy"] = cy_idx.loc[pd.MultiIndex.from_frame(s2[["cell_id", "year"]])].values
s2["step"] = s2.month - 3
base = pd.read_csv(TAB / "baseline_scores.csv")
base = base[base.method == "VHI Kogan"].set_index("set").n_cell_months
cnt = s2.groupby("set").size()
assert all(cnt[s] == base[s] for s in SETS), (cnt.to_dict(), base.to_dict())
L.append(f"D2: {len(cy)} cell-years, {len(s2)} samples; per set " + ", ".join(f"{s} {cnt[s]}" for s in SETS)
         + " = baseline_scores.csv")

# ---- the four references from the sample table equal s15's CV folds


def tune_cuts(df):                                     # copied from s15_models.py
    g = df.groupby(["cell_id", "year", "month"], sort=True)
    gid, ng, y = g.ngroup().values, g.ngroups, g.cls.first().values
    best = (-1, (20, 30, 40))
    for cuts in itertools.combinations(np.arange(10, 65, 5), 3):
        p, n = vote(gid, ng, np.digitize(df.VHI_clip.values, cuts))
        f1 = metrics(y[n >= MIN_PIX], p[n >= MIN_PIX])["macro_F1"]
        if f1 > best[0]:
            best = (f1, cuts)
    return best[1]


ref = pd.read_csv(TAB / "A_v2_cv_folds.csv")
tr = s1[s1.set == "train"]
years = sorted(tr.year.unique())
res = []
for y in years:
    va, other = tr[tr.year == y], tr[tr.year != y]
    cal = other.groupby(["cell_id", "year", "month"]).cls.first().reset_index()
    cal = cal.groupby("month").cls.agg(lambda s: s.value_counts().idxmax())
    pred = {"always none": np.full(len(va), 3), "calendar": va.month.map(cal).values,
            "VHI Kogan": np.digitize(va.VHI_clip, [20, 30, 40]),
            "VHI tuned": np.digitize(va.VHI_clip, tune_cuts(other))}
    for name, p in pred.items():
        cm = majority(va.assign(p=p), "p")
        res.append({"year": y, "method": name, **metrics(cm.cls.values, cm.pred.values)})
res = pd.DataFrame(res).merge(ref, on=["year", "method"], suffixes=("", "_s15"))
assert len(res) == 4 * len(years) == 44, len(res)
assert np.allclose(res.macro_F1, res.macro_F1_s15) and np.allclose(res.QWK, res.QWK_s15), "references differ"
L.append(f"references: 4 rules x {len(years)} folds equal A_v2_cv_folds.csv (macro F1 and QWK); "
         f"VHI tuned mean {res[res.method == 'VHI tuned'].macro_F1.mean():.3f}")

# ---- save
set_code = {s: i for i, s in enumerate(SETS)}
np.savez_compressed(
    OUT / "corak_dl.npz",
    seq_names=np.array(SEQ), lc_classes=np.array(LC), sets=np.array(SETS),
    d2_names=np.array([f"{v}_p{int(q * 100)}" for v in D2V for q in Q] + ["valid_share"]),
    Xp=Xp, py_pid=py.pid.values, py_year=py.year.values, py_cell=py.cell_id.values,
    py_elev=py.elev.values.astype(np.float32), py_lc=lc_idx.astype(np.int8),
    s1_py=s1.py.values, s1_step=s1.step.values.astype(np.int8), s1_cell=s1.cell_id.values, s1_year=s1.year.values,
    s1_month=s1.month.values.astype(np.int8), s1_cls=s1.cls.values.astype(np.int8),
    s1_spei3=s1.spei3.values.astype(np.float32), s1_set=s1.set.map(set_code).values.astype(np.int8),
    s1_fit=s1.fit.values, s1_vhi=s1.VHI_clip.values.astype(np.float32),
    Xc=Xc, cy_cell=cy.cell_id.values, cy_year=cy.year.values,
    s2_cy=s2.cy.values, s2_step=s2.step.values.astype(np.int8), s2_cell=s2.cell_id.values, s2_year=s2.year.values,
    s2_month=s2.month.values.astype(np.int8), s2_cls=s2.cls.values.astype(np.int8),
    s2_spei3=s2.spei3.values.astype(np.float32), s2_set=s2.set.map(set_code).values.astype(np.int8),
    s2_npix=s2.npix.values.astype(np.int16))
L.append(f"saved {OUT / 'corak_dl.npz'} ({(OUT / 'corak_dl.npz').stat().st_size / 1e6:.0f} MB) in {time.time() - t0:.0f} s")
txt = "\n".join(L)
(TAB / "dl_dataset_check.txt").write_text(txt + "\n")
print(txt)
