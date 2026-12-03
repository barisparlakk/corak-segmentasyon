"""Phase 2, deep learning: D3 patch CNN in the 11-fold leave-one-year-out CV.

Mechanics: docs/spec.md, "D3 mechanics, fixed Thu 3 Dec". Inputs: data/dl/d3_ndvi_lst_90m.npz (s26c_d3_data.py)
and the D2 samples in data/dl/corak_dl.npz (s25).

  python s26d_d3_model.py selftest   synthetic patches: a planted class pattern is learned; VHI formula checks
  python s26d_d3_model.py smoke      real patches, RANDOM labels, one fold, one epoch, one seed
  python s26d_d3_model.py check      inputs only: patch-mean VHI against the sample pixels' VHI (fold 2018)
  python s26d_d3_model.py run        the declared CV, run once

Per fold y: per-pixel NDVI/LST min and max per calendar month over the other training years (>= 5 valid years),
VHI = (VCI + TCI) / 2 clipped 0-100 on 64 x 64 patches at 90 m centred on each cell. Two channels: standardised VHI
(fold training patches, clipped +-5, missing -> 0) and the valid mask. Small CNN; same training and pass rule as
D1/D2. The references are recomputed and must equal A_v2_cv_folds.csv.

Outputs (run): outputs/tables/D3_cv_folds.csv, D3_cv_summary.csv, outputs/models/D3_decision.json
"""
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pyproj import Transformer

from config import CLIMATE_DIR, CRS_UTM, DATA, ROOT
from s13_eval import MIN_PIX, SETS, majority, metrics, vote

MODE = sys.argv[1] if len(sys.argv) > 1 else "run"
TAB, MODELS = ROOT / "outputs" / "tables", ROOT / "outputs" / "models"
EPOCHS, SEEDS, BATCH, LR, CLIP, PATCH, MIN_YEARS, NODATA = 20, [0, 1, 2], 256, 1e-3, 5.0, 64, 5, -32768
torch.set_num_threads(8)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"   # 0.26 ms/patch on MPS vs 0.72 on CPU (timed on random data)


class PatchCNN(nn.Module):
    def __init__(self):
        super().__init__()
        blk = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
        self.f = nn.Sequential(*blk(2, 16), *blk(16, 32), *blk(32, 64), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(64, 4))

    def forward(self, x):
        return self.head(self.f(x))


def train_predict(X, fit_i, fit_y, pred_i, epochs=None, seeds=None):
    """X: [n, 2, P, P] tensor. Fit on rows fit_i with classes fit_y; return averaged softmax for rows pred_i."""
    epochs, seeds = epochs or EPOCHS, seeds or SEEDS
    w = torch.tensor(len(fit_y) / (4 * np.bincount(fit_y, minlength=4).clip(1)), dtype=torch.float32).to(DEV)
    fi, fy = torch.tensor(np.asarray(fit_i)), torch.tensor(np.asarray(fit_y), dtype=torch.long)
    pi = torch.tensor(np.asarray(pred_i))
    prob = torch.zeros(len(pi), 4)
    for seed in seeds:
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        m, loss_f = PatchCNN().to(DEV), nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.Adam(m.parameters(), lr=LR)
        m.train()
        for _ in range(epochs):
            perm = torch.randperm(len(fi), generator=gen)
            for k in range(0, len(perm), BATCH):
                b = perm[k:k + BATCH]
                opt.zero_grad()
                loss_f(m(X[fi[b]].to(DEV)), fy[b].to(DEV)).backward()
                opt.step()
        m.eval()
        with torch.no_grad():
            for k in range(0, len(pi), 2048):
                prob[k:k + 2048] += torch.softmax(m(X[pi[k:k + 2048]].to(DEV)), 1).cpu()
    return (prob / len(seeds)).numpy()


def vhi(ndvi, lst, ref_years):
    """ndvi, lst: float32 [cells, years, P, P] for one calendar month (NaN = missing). Per-pixel min/max over
    `ref_years` (>= MIN_YEARS valid); returns VHI clipped 0-100 for every year (NaN where undefined)."""
    n, l = ndvi[:, ref_years], lst[:, ref_years]
    with np.errstate(all="ignore"):
        okn = (~np.isnan(n)).sum(1) >= MIN_YEARS
        okl = (~np.isnan(l)).sum(1) >= MIN_YEARS
        nmin, nmax = np.nanmin(n, 1), np.nanmax(n, 1)
        lmin, lmax = np.nanmin(l, 1), np.nanmax(l, 1)
        vci = 100 * (ndvi - nmin[:, None]) / (nmax - nmin)[:, None]
        tci = 100 * (lmax[:, None] - lst) / (lmax - lmin)[:, None]
        v = np.clip((vci + tci) / 2, 0, 100)
    bad = ~(okn & okl)                                     # [cells, P, P]
    v = np.where(bad[:, None], np.nan, v)
    v[~np.isfinite(v)] = np.nan
    return v.astype(np.float32)


def standardise(V, stat_rows):
    """V: [n, P, P] VHI with NaN. Two-channel tensor: standardised VHI (stats from stat_rows), valid mask."""
    s = V[stat_rows]
    mu, sd = np.nanmean(s), np.nanstd(s)
    ok = ~np.isnan(V)
    x = np.nan_to_num(np.clip((V - mu) / sd, -CLIP, CLIP), nan=0.0)
    return torch.as_tensor(np.stack([x, ok.astype(np.float32)], 1), dtype=torch.float32)


def tune_cuts(df):                                       # copied from s15_models.py
    g = df.groupby(["cell_id", "year", "month"], sort=True)
    gid, ng, y = g.ngroup().values, g.ngroups, g.cls.first().values
    best = (-1, (20, 30, 40))
    for cuts in itertools.combinations(np.arange(10, 65, 5), 3):
        p, n = vote(gid, ng, np.digitize(df.VHI_clip.values, cuts))
        f1 = metrics(y[n >= MIN_PIX], p[n >= MIN_PIX])["macro_F1"]
        if f1 > best[0]:
            best = (f1, cuts)
    return best[1]


# ---------------------------------------------------------------- self-test
if MODE == "selftest":
    rng = np.random.default_rng(0)
    # VHI formula on known values: 4 reference years with NDVI 0.2..0.5 and LST 20..50; then NDVI 0.5 and LST 20
    nd = np.full((1, 6, 2, 2), np.nan, np.float32)
    ls = np.full((1, 6, 2, 2), np.nan, np.float32)
    nd[0, :5], ls[0, :5] = np.array([.2, .3, .4, .5, .35])[:, None, None], np.array([20, 30, 40, 50, 35])[:, None, None]
    nd[0, 5], ls[0, 5] = 0.5, 20
    v = vhi(nd, ls, [0, 1, 2, 3, 4])
    assert np.allclose(v[0, 5], 100) and np.allclose(v[0, 4], 50), v[0, :, 0, 0]
    assert np.isnan(vhi(nd, ls, [0, 1, 2, 3])).all(), "fewer than 5 reference years must give NaN"
    print("selftest: VHI formula and the 5-year rule OK")
    n = 3000
    y = rng.integers(0, 4, n)
    V = rng.uniform(40, 60, (n, PATCH, PATCH)).astype(np.float32)
    level = np.array([0, 30, 70, 100])                     # class c: a 16 x 16 square of VHI level[c], anywhere
    for k in range(n):
        r0, c0 = rng.integers(0, PATCH - 16, 2)
        V[k, r0:r0 + 16, c0:c0 + 16] = level[y[k]]
    V[rng.random(V.shape) < 0.1] = np.nan
    X = standardise(V, np.arange(n // 2))
    p = train_predict(X, np.arange(n // 2), y[:n // 2], np.arange(n // 2, n), epochs=15, seeds=[0]).argmax(1)
    f1 = metrics(y[n // 2:], p)["macro_F1"]
    print(f"selftest: planted square anywhere, macro F1 {f1:.2f} (expected >= 0.9)")
    assert f1 >= 0.9
    sys.exit(0)

# ---------------------------------------------------------------- data
d = np.load(DATA / "dl" / "corak_dl.npz")
g = np.load(DATA / "dl" / "d3_ndvi_lst_90m.npz")
YEARS, MONTHS, (_, _, LEFT, _, _, TOP) = list(g["years"]), list(g["months"]), g["transform"]
raw, veg = g["data"], g["veg"]                             # [years, 2, months, H, W] int16
s1 = pd.DataFrame({k[3:]: d[k] for k in d.files if k.startswith("s1_")}).rename(columns={"cell": "cell_id", "vhi": "VHI_clip"})
s2 = pd.DataFrame({k[3:]: d[k] for k in d.files if k.startswith("s2_")}).rename(columns={"cell": "cell_id"})
for s in (s1, s2):
    s["set"] = np.array(SETS)[s.set]
cells = pd.read_csv(CLIMATE_DIR / "cells.csv").set_index("cell_id")
ucell = np.sort(s2.cell_id.unique())
x, yv = Transformer.from_crs("EPSG:4326", CRS_UTM, always_xy=True).transform(cells.loc[ucell, "lon"].values,
                                                                               cells.loc[ucell, "lat"].values)
c0 = np.round((x - LEFT) / 90 - PATCH / 2).astype(int)
r0 = np.round((TOP - yv) / 90 - PATCH / 2).astype(int)
pad = PATCH
H, W = veg.shape
rr = r0[:, None] + np.arange(PATCH)[None, :] + pad          # [cells, P] rows in the padded grid
cc = c0[:, None] + np.arange(PATCH)[None, :] + pad
vegp = np.pad(veg, pad)[rr[:, :, None], cc[:, None, :]]  # [cells, P, P]
patch = {}                                                 # (band, month index) -> float32 [cells, years, P, P]
for b in range(2):
    for mi in range(len(MONTHS)):
        a = np.pad(raw[:, b, mi].astype(np.float32), ((0, 0), (pad, pad), (pad, pad)), constant_values=NODATA)
        a = a[:, rr[:, :, None], cc[:, None, :]].transpose(1, 0, 2, 3)
        a[(a == NODATA) | ~vegp[:, None]] = np.nan
        patch[b, mi] = a / (10000 if b == 0 else 100)
del raw
cidx = pd.Series(np.arange(len(ucell)), index=ucell)
yidx = {yr: i for i, yr in enumerate(YEARS)}
s2["ci"] = cidx.loc[s2.cell_id].values
s2["yi"] = s2.year.map(yidx)
s2["mi"] = s2.month - MONTHS[0]
tr1, tr2 = s1[s1.set == "train"], s2[s2.set == "train"]
years = sorted(tr2.year.unique())
ALL_YEARS = list(years)
print(f"D3: {len(ucell)} cells, patches {PATCH}x{PATCH} at 90 m, vegetation share in patches {vegp.mean():.1%}; "
      f"{len(tr2)} training-set samples; folds {years}", flush=True)

if MODE == "smoke":
    years, EPOCHS, SEEDS = years[:1], 1, [0]
    s2["cls"] = np.random.default_rng(99).integers(0, 4, len(s2))
    tr2 = s2[s2.set == "train"]
    print("SMOKE: random labels, 1 fold, 1 epoch, 1 seed", flush=True)


def fold_vhi(rows, ref_years):
    """VHI patch [len(rows), P, P] for sample rows (ci, yi, mi), references from ref_years (calendar years)."""
    ri = [yidx[yr] for yr in ref_years]
    out = np.full((len(rows), PATCH, PATCH), np.nan, np.float32)
    for mi in range(len(MONTHS)):
        sel = np.flatnonzero(rows.mi.values == mi)
        if len(sel) == 0:
            continue
        v = vhi(patch[0, mi], patch[1, mi], ri)            # [cells, years, P, P]
        out[sel] = v[rows.ci.values[sel], rows.yi.values[sel]]
    return out


if MODE == "check":                                       # inputs only, no labels: patch VHI vs the sample pixels' VHI
    y = 2018
    rows = tr2[tr2.year == y]
    V = fold_vhi(rows, [yr for yr in ALL_YEARS if yr != y])
    pm = np.nanmean(V.reshape(len(V), -1), 1)
    pv = tr1[tr1.year == y].groupby(["cell_id", "year", "month"]).VHI_clip.mean()
    sv = pv.loc[pd.MultiIndex.from_frame(rows[["cell_id", "year", "month"]])].values
    ok = np.isfinite(pm)
    print(f"check {y}: {len(rows)} cell-months; r(patch mean VHI, sample-pixel mean VHI) = "
          f"{np.corrcoef(pm[ok], sv[ok])[0, 1]:.3f}; means {pm[ok].mean():.1f} vs {sv[ok].mean():.1f}")
    sys.exit(0)

res = []
for y in years:
    t0 = time.time()
    va2, fit2 = tr2[tr2.year == y], tr2[tr2.year != y]
    rows = pd.concat([fit2, va2])
    V = fold_vhi(rows, [yr for yr in ALL_YEARS if yr != y])
    X = standardise(V, np.arange(len(fit2)))
    p = train_predict(X, np.arange(len(fit2)), fit2.cls.values, np.arange(len(fit2), len(rows))).argmax(1)
    m = metrics(va2.cls.values, p)
    out = [{"year": y, "method": "D3 patch CNN", "macro_F1": m["macro_F1"], "QWK": m["QWK"],
            "valid_share_val": float((~np.isnan(V[len(fit2):])).mean())}]
    if MODE == "run":
        va1, ot1 = tr1[tr1.year == y], tr1[tr1.year != y]
        cal = ot1.groupby(["cell_id", "year", "month"]).cls.first().reset_index()
        cal = cal.groupby("month").cls.agg(lambda s: s.value_counts().idxmax())
        for name, pp in {"always none": np.full(len(va1), 3), "calendar": va1.month.map(cal).values,
                         "VHI Kogan": np.digitize(va1.VHI_clip, [20, 30, 40]),
                         "VHI tuned": np.digitize(va1.VHI_clip, tune_cuts(ot1))}.items():
            cm = majority(va1.assign(p=pp), "p")
            mm = metrics(cm.cls.values, cm.pred.values)
            out.append({"year": y, "method": name, "macro_F1": mm["macro_F1"], "QWK": mm["QWK"]})
    res += out
    print(f"  fold {y}: " + ", ".join(f"{r['method']} {r['macro_F1']:.2f}" for r in out)
          + f"; valid pixels in held-out patches {out[0]['valid_share_val']:.0%}  ({time.time() - t0:.0f} s)", flush=True)

if MODE == "smoke":
    print("SMOKE done: the code path runs end to end (scores above are on random labels and mean nothing).")
    sys.exit(0)

cv = pd.DataFrame(res)
refs = ["always none", "calendar", "VHI Kogan", "VHI tuned"]
chk = cv[cv.method.isin(refs)].merge(pd.read_csv(TAB / "A_v2_cv_folds.csv"), on=["year", "method"], suffixes=("", "_s15"))
assert len(chk) == 44 and np.allclose(chk.macro_F1, chk.macro_F1_s15) and np.allclose(chk.QWK, chk.QWK_s15), \
    "references differ from A_v2_cv_folds.csv"
cv.to_csv(TAB / "D3_cv_folds.csv", index=False)
wide = cv.pivot(index="year", columns="method", values="macro_F1")
best_ref = wide[refs].mean().idxmax()
summary = cv.groupby("method")[["macro_F1", "QWK"]].agg(["mean", "std"]).round(3)
summary["beats_best_ref_folds"] = [(wide[k] > wide[best_ref]).sum() for k in summary.index]
summary.to_csv(TAB / "D3_cv_summary.csv")
pd.set_option("display.width", 200)
print(f"\nreferences equal A_v2_cv_folds.csv in all 11 folds\nCV summary, best reference: {best_ref}\n{summary.to_string()}")
print("\nmacro F1 per fold:\n" + wide.round(2).to_string())
c = "D3 patch CNN"
passing = [c] if (wide[c].mean() >= wide[best_ref].mean() + 0.03
                  and (wide[c] > wide[best_ref]).sum() >= 2 / 3 * len(years)) else []
(MODELS / "D3_decision.json").write_text(json.dumps(
    {"best_reference": best_ref, "passing": passing, "cv_mean_macro_F1": wide.mean().round(4).to_dict(),
     "settings": {"epochs": EPOCHS, "seeds": SEEDS, "batch": BATCH, "lr": LR, "clip": CLIP, "patch": PATCH}}, indent=2))
print(f"\npassing: {passing if passing else 'none'}" + ("" if passing else " -> no test set will be scored"))
