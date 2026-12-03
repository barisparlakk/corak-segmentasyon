"""Phase 2, deep learning, step 2: D1 (per-pixel GRU) and D2 (per-cell GRU) in the 11-fold leave-one-year-out CV.

Declared in docs/spec.md: "Deep-learning candidates", the addendum, and "D1/D2 dataset and training mechanics,
fixed Thu 3 Dec before any deep-learning code ran". Input: data/dl/corak_dl.npz (s25_dl_dataset.py).

  python s26_dl_models.py selftest   synthetic data: a label read at step t is learned, a label from step t+1 is not
  python s26_dl_models.py smoke      real inputs, RANDOM labels, one fold, one epoch, one seed: the code path only
  python s26_dl_models.py run        the declared CV, run once

Per fold y (a training year): fit on the training cells in the other training years, predict the training cells in y.
  D1: fit samples = s15's capped fit rows; every valid pixel-month of y is predicted; pixel classes are combined by
      majority vote per cell-month (s13), so it is scored on exactly the rows s15 scored.
  D2: cell-months with >= 5 valid pixels; the class is predicted per cell-month directly.
  Inputs standardised with the fold's training rows (valid steps), clipped to [-5, 5], missing -> 0, plus a
  missing flag per step. GRU forward only; the output at step t is used. Class-weighted cross-entropy, Adam 1e-3,
  batch 256, 20 epochs, seeds 0-2 with softmax averaged.
References (always none, calendar, VHI Kogan, VHI tuned) are recomputed in the same folds and must equal
A_v2_cv_folds.csv. PASS RULE: mean CV macro F1 >= best reference + 0.03 AND better than it in >= 2/3 of folds.
No test set is scored here.

Outputs (run): outputs/tables/D_cv_folds.csv, D_cv_summary.csv, outputs/models/D_decision.json
"""
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import CLIMATE_DIR, DATA, ROOT
from s13_eval import MIN_PIX, SETS, majority, metrics, vote

MODE = sys.argv[1] if len(sys.argv) > 1 else "run"
TAB, MODELS = ROOT / "outputs" / "tables", ROOT / "outputs" / "models"
EPOCHS, SEEDS, BATCH, LR, CLIP = 20, [0, 1, 2], 256, 1e-3, 5.0
torch.set_num_threads(8)


class GRUNet(nn.Module):
    def __init__(self, nin, hidden, drop):
        super().__init__()
        self.gru = nn.GRU(nin, hidden, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(hidden, 4)

    def forward(self, x, step):
        h, _ = self.gru(x)                                  # forward only: h[:, t] has seen steps <= t
        return self.out(self.drop(h[torch.arange(len(step)), step]))


def train_predict(X, fit_i, fit_t, fit_y, pred_i, pred_t, hidden, drop, epochs=None, seeds=None):
    """X: [n_seq, steps, nin] tensor. Fit on (sequence fit_i, step fit_t, class fit_y); return the averaged
    softmax for (pred_i, pred_t)."""
    epochs, seeds = epochs or EPOCHS, seeds or SEEDS     # read at call time (smoke changes them)
    w = torch.tensor(len(fit_y) / (4 * np.bincount(fit_y, minlength=4).clip(1)), dtype=torch.float32)
    fi, ft, fy = (torch.tensor(np.asarray(a), dtype=torch.long) for a in (fit_i, fit_t, fit_y))
    pi, pt = torch.as_tensor(pred_i, dtype=torch.long), torch.as_tensor(pred_t, dtype=torch.long)
    prob = torch.zeros(len(pi), 4)
    for seed in seeds:
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        m = GRUNet(X.shape[2], hidden, drop)
        opt = torch.optim.Adam(m.parameters(), lr=LR)
        loss_f = nn.CrossEntropyLoss(weight=w)
        m.train()
        for _ in range(epochs):
            perm = torch.randperm(len(fi), generator=gen)
            for k in range(0, len(perm), BATCH):
                b = perm[k:k + BATCH]
                opt.zero_grad()
                loss_f(m(X[fi[b]], ft[b]), fy[b]).backward()
                opt.step()
        m.eval()
        with torch.no_grad():
            for k in range(0, len(pi), 8192):
                prob[k:k + 8192] += torch.softmax(m(X[pi[k:k + 8192]], pt[k:k + 8192]), 1)
    return (prob / len(seeds)).numpy()


def build_inputs(Xraw, stat_rows, static=None):
    """Standardise with the valid values of `stat_rows` only, clip, fill missing with 0, add the missing flag
    (a step is missing when its first input is NaN) and the static inputs repeated over steps."""
    s = Xraw[stat_rows]
    mu, sd = np.nanmean(s, axis=(0, 1)), np.nanstd(s, axis=(0, 1))
    miss = np.isnan(Xraw[:, :, 0])
    x = np.nan_to_num(np.clip((Xraw - mu) / np.where(sd > 0, sd, 1), -CLIP, CLIP), nan=0.0)
    parts = [x, miss[:, :, None].astype(np.float32)]
    if static is not None:
        parts.append(np.repeat(static(stat_rows)[:, None, :], Xraw.shape[1], 1))
    return torch.as_tensor(np.concatenate(parts, 2), dtype=torch.float32)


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


# ---------------------------------------------------------------- self-test on synthetic data
if MODE == "selftest":
    rng = np.random.default_rng(0)
    n, steps = 8000, 8
    X = rng.normal(size=(n, steps, 3)).astype(np.float32)
    t = rng.integers(1, steps - 1, n)
    X[rng.random((n, steps)) < 0.05] = np.nan
    X[np.arange(n), t] = rng.normal(size=(n, 3))                # the sample's own step is valid
    cut = lambda v: np.digitize(v, [-1.0, -0.3, 0.4])
    Xt = build_inputs(X, np.arange(n // 2))
    fit, val = np.arange(n // 2), np.arange(n // 2, n)
    for name, lab, lo, hi in [("label from step t", cut(X[np.arange(n), t, 0]), 0.80, 1.01),
                              ("label from step t+1 (future)", cut(np.nan_to_num(X[np.arange(n), t + 1, 0])), 0.0, 0.40)]:
        p = train_predict(Xt, fit, t[fit], lab[fit], val, t[val], 16, 0.0, epochs=30, seeds=[0]).argmax(1)
        f1 = metrics(lab[val], p)["macro_F1"]
        print(f"selftest {name}: macro F1 {f1:.2f} (expected {lo}-{hi})")
        assert lo <= f1 <= hi, name
    m = GRUNet(3, 8, 0.0).eval()
    x = torch.randn(4, steps, 3)
    y0 = m(x, torch.tensor([2, 2, 2, 2]))
    x[:, 3:] = torch.randn(4, steps - 3, 3)
    assert torch.allclose(y0, m(x, torch.tensor([2, 2, 2, 2]))), "a later step changed the output at t"
    print("selftest: changing steps after t leaves the output at t unchanged. OK")
    sys.exit(0)

# ---------------------------------------------------------------- data
d = np.load(DATA / "dl" / "corak_dl.npz")
lab = pd.read_csv(CLIMATE_DIR / "labels_cell_month.csv", usecols=["cell_id", "split"]).drop_duplicates("cell_id")
train_cells = set(lab.cell_id[lab.split == "train"])
s1 = pd.DataFrame({k[3:]: d[k] for k in d.files if k.startswith("s1_")})
s2 = pd.DataFrame({k[3:]: d[k] for k in d.files if k.startswith("s2_")})
s1 = s1.rename(columns={"cell": "cell_id", "vhi": "VHI_clip"})
s2 = s2.rename(columns={"cell": "cell_id"})
for s in (s1, s2):
    s["set"] = np.array(SETS)[s.set]
py_cell, py_year, cy_cell, cy_year = d["py_cell"], d["py_year"], d["cy_cell"], d["cy_year"]
py_train, cy_train = np.isin(py_cell, list(train_cells)), np.isin(cy_cell, list(train_cells))
lc1h = np.eye(len(d["lc_classes"]), dtype=np.float32)[d["py_lc"]]
elev = d["py_elev"]
tr1, tr2 = s1[s1.set == "train"], s2[s2.set == "train"]
years = sorted(tr1.year.unique())
ALL_YEARS = list(years)
assert years == sorted(tr2.year.unique()) and len(years) == 11
print(f"D1 {len(d['Xp'])} sequences, {len(tr1)} training-set samples ({int(tr1.fit.sum())} fit rows); "
      f"D2 {len(d['Xc'])} sequences, {len(tr2)} samples; folds {years}", flush=True)

if MODE == "smoke":
    years = years[:1]
    EPOCHS, SEEDS = 1, [0]
    rr = np.random.default_rng(99)
    s1["cls"] = rr.integers(0, 4, len(s1))                     # random labels: no real score can be read
    s2["cls"] = rr.integers(0, 4, len(s2))
    tr1, tr2 = s1[s1.set == "train"], s2[s2.set == "train"]
    print("SMOKE: random labels, 1 fold, 1 epoch, 1 seed", flush=True)

res = []
for y in years:
    t0 = time.time()
    va1, ot1 = tr1[tr1.year == y], tr1[tr1.year != y]
    fit1 = ot1[ot1.fit]
    va2, fit2 = tr2[tr2.year == y], tr2[tr2.year != y]
    pred = {}
    if MODE == "run":
        cal = ot1.groupby(["cell_id", "year", "month"]).cls.first().reset_index()
        cal = cal.groupby("month").cls.agg(lambda s: s.value_counts().idxmax())
        pred.update({"always none": np.full(len(va1), 3), "calendar": va1.month.map(cal).values,
                     "VHI Kogan": np.digitize(va1.VHI_clip, [20, 30, 40]),
                     "VHI tuned": np.digitize(va1.VHI_clip, tune_cuts(ot1))})
    # D1
    rows1 = np.flatnonzero(py_train & (py_year != y) & np.isin(py_year, ALL_YEARS))

    def static(r):
        e = (elev - elev[r].mean()) / elev[r].std()
        return np.concatenate([np.clip(e, -CLIP, CLIP)[:, None], lc1h], 1)

    X1 = build_inputs(d["Xp"], rows1, lambda r: static(r))
    p1 = train_predict(X1, fit1.py.values, fit1.step.values, fit1.cls.values, va1.py.values, va1.step.values,
                       32, 0.2).argmax(1)
    pred["D1 pixel GRU"] = p1
    out = []
    for name, p in pred.items():
        cm = majority(va1.assign(p=p), "p")
        out.append({"year": y, "method": name, **{k: metrics(cm.cls.values, cm.pred.values)[k] for k in ("macro_F1", "QWK")}})
    # D2
    rows2 = np.flatnonzero(cy_train & (cy_year != y) & np.isin(cy_year, ALL_YEARS))
    X2 = build_inputs(d["Xc"], rows2)
    p2 = train_predict(X2, fit2.cy.values, fit2.step.values, fit2.cls.values, va2.cy.values, va2.step.values,
                       16, 0.0).argmax(1)
    m2 = metrics(va2.cls.values, p2)
    out.append({"year": y, "method": "D2 cell GRU", "macro_F1": m2["macro_F1"], "QWK": m2["QWK"]})
    res += out
    print(f"  fold {y}: " + ", ".join(f"{r['method']} {r['macro_F1']:.2f}" for r in out)
          + f"  ({time.time() - t0:.0f} s)", flush=True)

if MODE == "smoke":
    print("SMOKE done: the code path runs end to end (scores above are on random labels and mean nothing).")
    sys.exit(0)

cv = pd.DataFrame(res)
refs = ["always none", "calendar", "VHI Kogan", "VHI tuned"]
chk = cv[cv.method.isin(refs)].merge(pd.read_csv(TAB / "A_v2_cv_folds.csv"), on=["year", "method"], suffixes=("", "_s15"))
assert len(chk) == 44 and np.allclose(chk.macro_F1, chk.macro_F1_s15) and np.allclose(chk.QWK, chk.QWK_s15), \
    "references differ from A_v2_cv_folds.csv"
cv.to_csv(TAB / "D_cv_folds.csv", index=False)
wide = cv.pivot(index="year", columns="method", values="macro_F1")
best_ref = wide[refs].mean().idxmax()
summary = cv.groupby("method")[["macro_F1", "QWK"]].agg(["mean", "std"]).round(3)
summary["beats_best_ref_folds"] = [(wide[m] > wide[best_ref]).sum() for m in summary.index]
summary.to_csv(TAB / "D_cv_summary.csv")
pd.set_option("display.width", 200)
print(f"\nreferences equal A_v2_cv_folds.csv in all 11 folds\nCV summary, best reference: {best_ref}\n{summary.to_string()}")
print("\nmacro F1 per fold:\n" + wide.round(2).to_string())
cands = ["D1 pixel GRU", "D2 cell GRU"]
passing = [m for m in cands if wide[m].mean() >= wide[best_ref].mean() + 0.03
           and (wide[m] > wide[best_ref]).sum() >= 2 / 3 * len(years)]
decision = {"best_reference": best_ref, "passing": passing, "cv_mean_macro_F1": wide.mean().round(4).to_dict(),
            "settings": {"epochs": EPOCHS, "seeds": SEEDS, "batch": BATCH, "lr": LR, "clip": CLIP,
                         "D1": {"hidden": 32, "dropout": 0.2}, "D2": {"hidden": 16, "dropout": 0.0}}}
(MODELS / "D_decision.json").write_text(json.dumps(decision, indent=2))
print(f"\npassing: {passing if passing else 'none'}" + ("" if passing else " -> no test set will be scored"))
