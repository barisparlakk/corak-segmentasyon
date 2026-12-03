"""Phase 3, Track C: what is scored (declared in docs/spec.md, "Phase 3", "Track C", Fri 4 Dec). EXPLORATORY.

11 Landsat folds (leave-one-year-out over the training years), the 33,642 s27 training cell-months. The frozen R8
(s27, round 2) is refitted unchanged; only the scored target changes. s27 is imported, never edited: modified
targets go into a COPY of s27.TR.

  python s32_rescore.py selftest   synthetic and shuffled-label checks, plus the 4-class reference re-derivation
                                   (A_v2_cv_folds.csv). Prints PASS/FAIL per check; writes nothing.
  python s32_rescore.py run        the declared run, ONCE (refuses if outputs/tables/C_rescore_summary.txt exists):
                                   C_rescore_folds.csv, C_seasonal.csv, C_spei12_folds.csv, C_rescore_summary.txt

C1 (primary): binary drought, SPEI-3 < -1 (s27 classes severe/moderate) against not. 2-class macro F1.
   R8: one cut-off on its predicted SPEI-3 from the 20-quantile grid of its inner out-of-fold predictions.
   References: always no drought; calendar (majority binary class per calendar month, fit years); VHI Kogan
   (pixel VHI < 30, cell class by pixel majority vote, s13.majority / MIN_PIX); VHI tuned (one pixel cut-off from
   10..60 step 5, tuned on the fit years, pixel vote). Pass rule: mean >= best reference mean + 0.03 and better
   than that reference in >= 2/3 of the 11 folds.
C2 (descriptive): the same at SPEI-3 < -0.5 (Kogan: VHI < 40); 4-class QWK of R8 (s27.fit_apply) and the
   references; seasonal province classes (n = 11).
C3 (different target): SPEI-12 classes (same cuts) from spei3.nc's D with s03.glo_spei (s16 recipe, 1991-2020
   reference); R8 refitted on SPEI-12; 4-class references tuned to SPEI-12. Not comparable to SPEI-3.

Binary coding follows s27's "low = dry": class 0 = drought, class 1 = no drought, so classify()/digitize and the
s13 vote (a full tie goes to the drier class) apply unchanged.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")                                  # n_jobs <= 4

import itertools  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MODE = sys.argv[1] if len(sys.argv) > 1 else "selftest"
if MODE not in ("selftest", "run"):
    sys.exit("usage: python s32_rescore.py selftest|run")
T0 = time.time()
from config import ROOT  # noqa: E402
if MODE == "run" and (ROOT / "outputs" / "tables" / "C_rescore_summary.txt").exists():
    sys.exit("C_rescore_summary.txt exists: Track C was already run once; nothing is run again")
sys.argv = [sys.argv[0], "lib"]                       # s27 builds its inputs and models, and runs no search
import s27_search as S                                # noqa: E402
from config import CLIMATE_DIR, SPEI_CUTS             # noqa: E402
from s13_eval import MIN_PIX, SETS, majority, metrics, vote   # noqa: E402

TAB = S.TAB
OUT = {k: TAB / f"C_{k}" for k in ("rescore_folds.csv", "rescore_summary.txt", "seasonal.csv", "spei12_folds.csv")}
TR, YEARS = S.TR, S.YEARS
KEY = ["cell_id", "year", "month"]
REFS = ["always none", "calendar", "VHI Kogan", "VHI tuned"]
VGRID1 = np.arange(10, 65, 5)                                     # one VHI cut-off: 10..60 step 5
VGRID3 = list(itertools.combinations(np.arange(10, 65, 5), 3))     # three cut-offs, as s15.tune_cuts
# task -> (number of classes, cell truth from the 4-class s27 cls, Kogan pixel cut-offs)
TASKS = {"4class": (4, lambda c: c, [20, 30, 40]),
         "C1": (2, lambda c: (c > 1).astype(int), [30]),             # drought = severe or moderate (SPEI-3 < -1)
         "C2": (2, lambda c: (c > 2).astype(int), [40])}             # drought = mild or worse (SPEI-3 < -0.5)


warnings.filterwarnings("ignore", message=".*only one label in common.*")   # QWK of a one-class fold (tuning loop)


# ---------------------------------------------------------------- scoring helpers
def adiff(a, b):
    """|a - b|, NaN-aware: 0 if both NaN, inf if only one is."""
    if np.isnan(a) and np.isnan(b):
        return 0.0
    return float(abs(a - b)) if np.isfinite(a - b) else np.inf


def bin_metrics(y, p):
    """2-class scores, class 0 = drought. macro F1 over the classes present in y or p (= s13.metrics);
    drought F1 is NaN when drought is absent from both; balanced accuracy = mean recall over the classes in y."""
    c = np.bincount(2 * np.asarray(y, int) + np.asarray(p, int), minlength=4).reshape(2, 2).astype(float)
    tp, fp, fn = np.diag(c), c.sum(0) - np.diag(c), c.sum(1) - np.diag(c)
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    present = (c.sum(0) + c.sum(1)) > 0
    iny = c.sum(1) > 0
    rec = tp / np.maximum(c.sum(1), 1)
    return {"macro_F1": float(f1[present].mean()), "drought_F1": float(f1[0]) if den[0] > 0 else np.nan,
            "bal_acc": float(rec[iny].mean())}


def task_metrics(task, y, p):
    if TASKS[task][0] == 4:
        m = metrics(y, p)
        return {"macro_F1": m["macro_F1"], "QWK": m["QWK"]}
    return bin_metrics(y, p)


def tune1(score, y):
    """One cut-off from the 20-quantile grid of `score` (s27.QGRID) maximising 2-class macro F1 of
    digitize(score, [cut]) vs y (0 = drought below the cut). Ties go to the first (lowest) cut."""
    ok = np.isfinite(score)
    s, yy = score[ok], y[ok]
    grid = np.quantile(s, S.QGRID)
    best, bc = -1.0, None
    for g in grid:
        f = bin_metrics(yy, (s >= g).astype(int))["macro_F1"]
        if f > best:
            best, bc = f, g
    return np.array([bc])


def pass_rule(wide, cand="R8"):
    """wide: folds x methods (macro F1). Best reference by mean; strict wins; >= 2/3 of the folds."""
    best = wide[REFS].mean().idxmax()
    wins = int((wide[cand] > wide[best]).sum())
    passed = bool(wide[cand].mean() >= wide[best].mean() + 0.03 and wins >= 2 / 3 * len(wide))
    return best, wins, passed


# ---------------------------------------------------------------- R8 (the s27.fit_apply loop, scores kept)
def r8_scores(D, fit_years, pred_rows):
    """As s27.fit_apply('R8', ...), but returns the continuous scores: inner out-of-fold predictions over the
    fit years (NaN elsewhere) and the refit's prediction for pred_rows."""
    fit = D.year.isin(fit_years).values
    oof = np.full(len(D), np.nan)
    for j in fit_years:
        oof[(D.year == j).values] = S.model_pred("R8", D, fit & (D.year != j).values, (D.year == j).values)
    return oof, S.model_pred("R8", D, fit, pred_rows)


def r8_loyo(D):
    """Outer leave-one-year-out over YEARS: {year: (inner oof over the other years, outer prediction)}."""
    out = {}
    for y in YEARS:
        out[y] = r8_scores(D, [z for z in YEARS if z != y], (D.year == y).values)
    return out


def r8_classes(D, task, loyo, y, truth):
    """R8 classes for outer year y on task (cut-offs from the inner oof only, as fit_apply)."""
    oof, pred = loyo[y]
    fit = (D.year != y).values
    if TASKS[task][0] == 4:
        return S.classify(pred, S.tune(oof[fit], truth[fit])), None
    cut = tune1(oof[fit], truth[fit])
    return S.classify(pred, cut), float(cut[0])


# ---------------------------------------------------------------- references (pixel rows, as s27.check_references)
def pixel_rows():
    d = S.d
    s1 = pd.DataFrame({k[3:]: d[k] for k in d.files if k.startswith("s1_")}).rename(
        columns={"cell": "cell_id", "vhi": "VHI_clip"})
    s1["set"] = np.array(SETS)[s1.set]
    return s1[s1.set == "train"].reset_index(drop=True)


def tune_vhi(df, grid):
    """s15.tune_cuts with a cut-off grid (tuples); df.cls is the task's truth."""
    g = df.groupby(KEY, sort=True)
    gid, ng, yy = g.ngroup().values, g.ngroups, g.cls.first().values
    best = (-1, grid[0])
    for cuts in grid:
        p, n = vote(gid, ng, np.digitize(df.VHI_clip.values, cuts))
        f1 = metrics(yy[n >= MIN_PIX], p[n >= MIN_PIX])["macro_F1"]
        if f1 > best[0]:
            best = (f1, cuts)
    return best[1]


def reference_folds(px, task):
    """px: training pixel rows whose `cls` already holds the task's 4-class or binary truth.
    Returns {year: DataFrame of scored cell-months (KEY, cls, method predictions)} and the tuned cut-offs."""
    k, _, kogan = TASKS[task]
    grid = VGRID3 if k == 4 else [(c,) for c in VGRID1]
    out, cuts = {}, {}
    for y in YEARS:
        va, other = px[px.year == y], px[px.year != y]
        cal = other.groupby(KEY).cls.first().reset_index()
        cal = cal.groupby("month").cls.agg(lambda q: q.value_counts().idxmax())
        cuts[y] = tune_vhi(other, grid)
        pred = {"always none": np.full(len(va), k - 1), "calendar": va.month.map(cal).values,
                "VHI Kogan": np.digitize(va.VHI_clip, kogan), "VHI tuned": np.digitize(va.VHI_clip, cuts[y])}
        cm = None
        for name, p in pred.items():
            c = majority(va.assign(p=p), "p")
            if cm is None:
                cm = c[KEY + ["cls"]].copy()
            assert (c[KEY].values == cm[KEY].values).all()
            cm[name] = c.pred.values
        out[y] = cm
    return out, cuts


def align(cm, D, y):
    """Row positions in D (year y) of the reference cell-months; asserts the same key set."""
    rows = D[D.year == y]
    pos = pd.Series(rows.index.values, index=pd.MultiIndex.from_frame(rows[KEY]))
    k = pd.MultiIndex.from_frame(cm[KEY])
    assert len(k) == len(rows) and k.isin(pos.index).all(), f"{y}: reference cell-months differ from s27.TR"
    return pos.loc[k].values


# ---------------------------------------------------------------- SPEI-k (s16 recipe)
def spei_k(k):
    """SPEI-k per cell-month from spei3.nc's D (rolling k-month sum, s03.glo_spei, 1991-2020 reference)."""
    import xarray as xr
    ds = xr.open_dataset(CLIMATE_DIR / "spei3.nc")
    from s03_spei import glo_spei
    t = ds.time.to_index()
    cells = pd.read_csv(CLIMATE_DIR / "cells_split.csv")
    acc = ds.D.rolling(time=k).sum().values
    s = glo_spei(acc, t.month.values, t.year.values)[:, cells.iy, cells.ix]
    lab = pd.DataFrame({"cell_id": np.tile(cells.cell_id.values, len(t)), "year": np.repeat(t.year, len(cells)),
                        "month": np.repeat(t.month, len(cells)), "s": s.ravel()})
    nc = ds.spei3.values[:, cells.iy, cells.ix].ravel()
    return lab, nc


def join_key(df, lab):
    v = df[KEY].merge(lab, on=KEY, how="left").s.values
    assert len(v) == len(df)
    return v


# ---------------------------------------------------------------- self-test
def selftest():
    res = {}

    def report(name, ok, msg):
        res[name] = ok
        print(f"{'PASS' if ok else 'FAIL'} ({name}) {msg}", flush=True)

    from sklearn.metrics import balanced_accuracy_score, f1_score
    rng = np.random.default_rng(0)
    # (a) binary macro F1 = sklearn over present classes; drought F1 and balanced accuracy too
    ok = True
    for _ in range(500):
        n = int(rng.integers(3, 200))
        y, p = rng.integers(0, 2, n), rng.integers(0, 2, n)
        if rng.random() < 0.3:
            p[:] = rng.integers(0, 2)
        if rng.random() < 0.2:
            y[:] = rng.integers(0, 2)
        m = bin_metrics(y, p)
        present = sorted(set(y) | set(p))
        ok &= abs(m["macro_F1"] - f1_score(y, p, labels=present, average="macro", zero_division=0)) < 1e-12
        ok &= abs(m["macro_F1"] - metrics(y, p)["macro_F1"]) < 1e-12
        if (y == 0).any() or (p == 0).any():
            ok &= abs(m["drought_F1"] - f1_score(y, p, labels=[0], average="macro", zero_division=0)) < 1e-12
        else:
            ok &= np.isnan(m["drought_F1"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ok &= abs(m["bal_acc"] - balanced_accuracy_score(y, p)) < 1e-12
    report("a", ok, "binary macro F1 = sklearn f1_score(macro, present classes) = s13.metrics; drought F1, "
                    "balanced accuracy = sklearn (500 random cases)")

    # (b) one-cut-off tuning recovers a known cut-off
    errs = []
    for true_cut in (-1.0, -0.5, 0.3):
        s = rng.normal(size=20000)
        y = (s + rng.normal(scale=0.05, size=s.size) >= true_cut).astype(int)
        errs.append(abs(tune1(s, y)[0] - true_cut))
    report("b", max(errs) < 0.15, f"tune1 recovers cut-offs -1.0/-0.5/0.3 within {max(errs):.3f} (tol 0.15)")

    # (c) 4-class references re-derived = A_v2_cv_folds.csv; reference cell-months = s27.TR keys
    t1 = time.time()
    px = pixel_rows()
    refs, _ = reference_folds(px, "4class")
    A = pd.read_csv(TAB / "A_v2_cv_folds.csv").set_index(["year", "method"])
    worst, keys_ok = 0.0, True
    for y in YEARS:
        cm = refs[y]
        try:
            pos = align(cm, TR, y)
            keys_ok &= bool((TR.cls.values[pos] == cm.cls.values).all())
        except AssertionError:
            keys_ok = False
        for mth in REFS:
            m = metrics(cm.cls.values, cm[mth].values)
            worst = max(worst, adiff(m["macro_F1"], A.loc[(y, mth), "macro_F1"]), adiff(m["QWK"], A.loc[(y, mth), "QWK"]))
    t_ref4 = time.time() - t1
    report("c", worst < 1e-12 and keys_ok,
           f"4 references x 11 folds re-derived: max |diff| vs A_v2_cv_folds.csv {worst:.1e}; reference cell-months "
           f"and their classes equal s27.TR in every fold: {keys_ok}  ({t_ref4:.0f} s)")

    # (d) shuffled labels (spei3 and cls permuted jointly): R8's binary C1 score has no skill
    t1 = time.time()
    Dsh = TR.copy()
    perm = rng.permutation(len(TR))
    Dsh["spei3"], Dsh["cls"] = TR.spei3.values[perm], TR.cls.values[perm]
    loyo = r8_loyo(Dsh)
    t_r8 = time.time() - t1
    yb = TASKS["C1"][1](Dsh.cls.values)
    r8f, nonef, same4 = [], [], True
    for y in YEARS:
        py = (Dsh.year == y).values
        p, _ = r8_classes(Dsh, "C1", loyo, y, yb)
        r8f.append(bin_metrics(yb[py], p)["macro_F1"])
        nonef.append(bin_metrics(yb[py], np.ones(py.sum(), int))["macro_F1"])
    t1 = time.time()
    for y in YEARS:                                     # (f) the scores loop = s27.fit_apply (4-class classes)
        py = (Dsh.year == y).values
        mine, _ = r8_classes(Dsh, "4class", loyo, y, Dsh.cls.values)
        same4 &= bool(np.array_equal(mine, S.fit_apply("R8", Dsh, [z for z in YEARS if z != y], py)))
    t_fa = time.time() - t1
    q = 1 - yb.mean()
    rand = 0.5 * (2 * q * 0.5 / (q + 0.5) + 2 * (1 - q) * 0.5 / (1.5 - q))
    report("d", np.mean(r8f) <= 0.55, f"shuffled labels: R8 binary mean macro F1 {np.mean(r8f):.3f} (no-skill ceiling "
           f"~0.5; random 50/50 calls {rand:.3f}); always no-drought {np.mean(nonef):.3f}; drought share {q:.3f} "
           f"(one-sided: <= 0.55)  (R8 11 folds {t_r8:.0f} s)")
    report("f", same4, f"R8 scores loop + s27.tune/classify = s27.fit_apply('R8') classes in all 11 shuffled folds "
                       f"({t_fa:.0f} s)")

    # (e) SPEI-k recipe: k = 3 reproduces spei3.nc and the s27 labels
    t1 = time.time()
    lab3, nc = spei_k(3)
    d_nc = np.nanmax(np.abs(lab3.s.values - nc))
    nan_same = bool((np.isnan(lab3.s.values) == np.isnan(nc)).all())
    v = join_key(TR, lab3)
    d_tr = np.nanmax(np.abs(v - TR.spei3.values))
    cls_same = bool((np.digitize(v, SPEI_CUTS) == TR.cls.values).all())
    lab12, _ = spei_k(12)
    v12 = join_key(TR, lab12)
    report("e", d_nc < 1e-9 and nan_same and d_tr < 1e-5 and not np.isnan(v).any() and cls_same,
           f"SPEI-k recipe at k=3: max |diff| vs spei3.nc {d_nc:.1e}, vs s27.TR.spei3 (float32) {d_tr:.1e}, classes "
           f"equal: {cls_same}; SPEI-12 defined on all TR rows: {not np.isnan(v12).any()}  ({time.time() - t1:.0f} s)")

    # timing projection for `run`: R8 passes: own SPEI-3 loop, fit_apply SPEI-3, fit_apply SPEI-12;
    # 4-class tuned references twice (SPEI-3 check, SPEI-12), binary references twice (cheap), SPEI-12 once
    est = T_INPUTS + t_r8 + 2 * max(t_fa, t_r8) + 2.3 * t_ref4 + 60
    print(f"\nestimated `run` wall time: ~{est / 60:.1f} min (inputs {T_INPUTS:.0f} s; R8 pass {t_r8:.0f} s x 3; "
          f"4-class tuned references {t_ref4:.0f} s x 2; binary references, SPEI-12 ~1 min)")
    print("ALL PASS" if all(res.values()) else f"FAILED: {[k for k, v in res.items() if not v]}")
    sys.exit(0 if all(res.values()) else 1)


# ---------------------------------------------------------------- the declared run (once)
def run():
    from s13_eval import metrics as m4
    log = [f"Track C (s32_rescore.py run, {pd.Timestamp.now():%Y-%m-%d %H:%M}): what is scored. EXPLORATORY: the 11 "
           "Landsat folds are spent (searched 31+ times); R8 was chosen on 4-class macro F1 in these same folds, so "
           "C1 is optimistic.", ""]
    checks = []
    px = pixel_rows()

    # ---- R8 on SPEI-3: continuous out-of-fold scores, and s27.fit_apply's 4-class classes
    t1 = time.time()
    loyo = r8_loyo(TR)
    fa = {y: S.fit_apply("R8", TR, [z for z in YEARS if z != y], (TR.year == y).values) for y in YEARS}
    print(f"R8 SPEI-3 folds ({time.time() - t1:.0f} s)", flush=True)

    rows = []
    for task in ("4class", "C1", "C2"):
        t1 = time.time()
        truth = TASKS[task][1](TR.cls.values)
        refs, rcuts = reference_folds(px.assign(cls=TASKS[task][1](px.cls.values)), task)
        for y in YEARS:
            py = (TR.year == y).values
            cm = refs[y]
            pos = align(cm, TR, y)
            assert (truth[pos] == cm.cls.values).all()
            p, cut = r8_classes(TR, task, loyo, y, truth)
            if task == "4class":
                checks.append(("own scores loop = s27.fit_apply", y, bool(np.array_equal(p, fa[y]))))
                p = fa[y]
            pr = pd.Series(p, index=np.flatnonzero(py))
            yt = cm.cls.values
            base = {"task": task, "year": y, "n_cell_months": len(cm),
                    "drought_share": float((yt == 0).mean()) if task != "4class" else np.nan}
            rows.append({**base, "method": "R8", **task_metrics(task, yt, pr.loc[pos].values), "cut": cut})
            for mth in REFS:
                rows.append({**base, "method": mth, **task_metrics(task, yt, cm[mth].values),
                             "cut": (str(tuple(int(c) for c in rcuts[y])) if mth == "VHI tuned" else None)})
        print(f"{task} scored ({time.time() - t1:.0f} s)", flush=True)
    F = pd.DataFrame(rows)

    # ---- checks against published numbers (recorded, never fatal after this point)
    A = pd.read_csv(TAB / "A_v2_cv_folds.csv").set_index(["year", "method"])
    E2 = pd.read_csv(TAB / "E2_search_outer.csv").query("config == 'R8'").set_index("year")
    f4 = F[F.task == "4class"].set_index(["year", "method"])
    dref = max(adiff(f4.loc[(y, mth), c], A.loc[(y, mth), c]) for y in YEARS for mth in REFS for c in ("macro_F1", "QWK"))
    dr8 = max(adiff(f4.loc[(y, "R8"), c], E2.loc[y, c]) for y in YEARS if y in E2.index for c in ("macro_F1", "QWK"))
    own_ok = all(c[2] for c in checks)
    if dref >= 1e-12 or not own_ok:                      # declared: references asserted first; nothing written yet
        sys.exit(f"ABORT before any output: 4-class references vs A_v2_cv_folds.csv max |diff| {dref:.1e}; "
                 f"own R8 loop = s27.fit_apply: {own_ok}")
    log += ["Checks:",
            f"  4-class references re-derived vs A_v2_cv_folds.csv: max |diff| {dref:.1e} "
            f"({'equal' if dref < 1e-12 else 'DIFFERENT'})",
            f"  R8 4-class (s27.fit_apply) vs E2_search_outer.csv R8 ({sum(y in E2.index for y in YEARS)} folds): "
            f"max |diff| {dr8:.1e} ({'equal' if dr8 < 1e-12 else 'DIFFERENT'})",
            f"  own R8 scores loop + s27.tune/classify = s27.fit_apply classes in every fold: {own_ok}"
            + ("" if own_ok else f" (differs in {[c[1] for c in checks if not c[2]]})"), ""]

    # ---- C1 (primary) and C2 binary
    def task_block(task, title, rule):
        W = F[F.task == task].pivot(index="year", columns="method", values="macro_F1")[["R8"] + REFS]
        S_ = F[F.task == task].groupby("method")[["macro_F1", "drought_F1", "bal_acc"]].mean().loc[["R8"] + REFS]
        best, wins, passed = pass_rule(W)
        single = int((F[(F.task == task) & (F.method == "R8")].drought_share.isin([0.0, 1.0])).sum())
        L = [title, "macro F1 per fold:", W.round(3).to_string(), "",
             "means (drought F1: NaN folds skipped; balanced accuracy = mean recall over the classes in the fold):",
             S_.round(3).to_string(),
             f"folds with a single true class (no drought or all drought): {single}",
             f"best reference: {best} ({W[best].mean():.3f}); R8 {W.R8.mean():.3f} "
             f"({W.R8.mean() - W[best].mean():+.3f}); R8 better in {wins}/{len(W)} folds"]
        if rule:
            L.append(f"declared pass rule (>= +0.03 and >= 2/3 of the 11 folds): {'PASSED' if passed else 'not met'}")
        return L + [""], best, wins, passed

    L1, b1, w1, p1 = task_block("C1", "C1 (PRIMARY): binary drought, SPEI-3 < -1 vs not; 2-class macro F1", True)
    L2, *_ = task_block("C2", "C2 (descriptive): binary drought, SPEI-3 < -0.5 vs not (VHI Kogan = VHI < 40)", False)
    W4 = F[F.task == "4class"].pivot(index="year", columns="method", values="QWK")[["R8"] + REFS]
    L4 = ["C2 (descriptive): 4-class QWK per fold (R8 = s27.fit_apply out-of-fold classes):", W4.round(3).to_string(),
          "means: " + ", ".join(f"{k} {v:.3f}" for k, v in W4.mean().items()),
          "4-class macro F1 means: " + ", ".join(
              f"{k} {v:.3f}" for k, v in F[F.task == "4class"].groupby("method").macro_F1.mean()
              .loc[["R8"] + REFS].items()), ""]

    # ---- C2 seasonal province classes (n = 11)
    def season(D, v, mask):
        """Per year: mean over months of the province-month mean of v (rows `mask`), the s27 convention."""
        g = pd.DataFrame({"year": D.year.values[mask], "month": D.month.values[mask], "v": v[mask]})
        return g.groupby(["year", "month"]).v.mean().groupby(level=0).mean()

    def tune_season(score, y):
        """Amendment (spec, Phase 3 Track C, before the run): with 10 seasonal points the 20-quantile grid of
        S.tune starts above the minimum, so the lowest year is always called severe. Here the candidate cut-offs
        are -inf, +inf and every midpoint between sorted scores; 3 non-decreasing cuts maximise macro F1
        (first maximum in a fixed order), so a class may stay empty."""
        import itertools
        v = np.sort(score)
        cand = np.concatenate([[-np.inf], (v[1:] + v[:-1]) / 2, [np.inf]])
        best, bc = -1.0, None
        for c in itertools.combinations_with_replacement(range(len(cand)), 3):
            cuts = cand[list(c)]
            f = S.fast_f1(y, np.digitize(score, cuts))
            if f > best:
                best, bc = f, cuts
        return bc

    allr = np.ones(len(TR), bool)
    truth_s = season(TR, TR.spei3.values, allr)
    tcls = pd.Series(np.digitize(truth_s.values, SPEI_CUTS), index=truth_s.index)
    vhi_s = season(TR, TR.p_VHI_clip_0.values, allr)
    srows = []
    for y in YEARS:
        oof, pred = loyo[y]
        py, fit = (TR.year == y).values, (TR.year != y).values
        full = np.full(len(TR), np.nan)
        full[py] = pred
        sc_out = season(TR, full, py).loc[y]
        sc_in = season(TR, oof, fit)
        cuts = tune_season(sc_in.values, tcls.loc[sc_in.index].values)
        vo = vhi_s.drop(y)
        vcuts = tune_season(vo.values, tcls.loc[vo.index].values)
        srows.append({"year": y, "spei3_season": truth_s[y], "true_cls": int(tcls[y]), "R8_season_score": sc_out,
                      "R8_cuts": str(np.round(cuts, 3).tolist()), "R8_cls": int(np.digitize([sc_out], cuts)[0]),
                      "VHI_season": vhi_s[y], "VHI_cuts": str(np.round(vcuts, 2).tolist()),
                      "VHI_cls": int(np.digitize([vhi_s[y]], vcuts)[0])})
    Sdf = pd.DataFrame(srows)
    yt = Sdf.true_cls.values
    sm = {"R8": m4(yt, Sdf.R8_cls.values), "always none": m4(yt, np.full(len(Sdf), 3)),
          "VHI season mean, cuts tuned the same way (context, not declared)": m4(yt, Sdf.VHI_cls.values)}
    Ls = ["C2 (descriptive): seasonal province classes, n = 11 (class of the April-October mean of province-month mean "
          "SPEI-3; R8 = the same mean of its outer predictions, 3 cut-offs from the inner out-of-fold seasonal means "
          "of the other 10 years; 2026 is April-September). No pass rule.",
          Sdf[["year", "spei3_season", "true_cls", "R8_season_score", "R8_cls", "VHI_cls"]].round(3).to_string(index=False),
          "  " + "; ".join(f"{k}: macro F1 {v['macro_F1']:.3f}, QWK {v['QWK']:.3f}, accuracy {v['accuracy']:.3f}"
                           for k, v in sm.items()),
          f"  r(R8 season score, SPEI-3 season mean) = {np.corrcoef(Sdf.R8_season_score, Sdf.spei3_season)[0, 1]:.3f}; "
          f"r(VHI season mean, SPEI-3 season mean) = {np.corrcoef(Sdf.VHI_season, Sdf.spei3_season)[0, 1]:.3f}", ""]

    # ---- C3: SPEI-12 classes, R8 refitted, 4-class references tuned to SPEI-12
    t1 = time.time()
    lab12, _ = spei_k(12)
    D2 = TR.copy()
    D2["spei3"] = join_key(D2, lab12)
    D2["cls"] = np.digitize(D2.spei3.values, SPEI_CUTS)
    px12 = px.copy()
    px12["spei3"] = join_key(px12, lab12)
    px12["cls"] = np.digitize(px12.spei3.values, SPEI_CUTS)
    assert not D2.spei3.isna().any() and not px12.spei3.isna().any(), "SPEI-12 missing on scored rows"
    refs12, rc12 = reference_folds(px12, "4class")
    rows12 = []
    for y in YEARS:
        py = (D2.year == y).values
        p = S.fit_apply("R8", D2, [z for z in YEARS if z != y], py)
        cm = refs12[y]
        pos = align(cm, D2, y)
        assert (D2.cls.values[pos] == cm.cls.values).all()
        pr = pd.Series(p, index=np.flatnonzero(py))
        base = {"year": y, "n_cell_months": len(cm), "share_moderate_or_severe": float((cm.cls.values <= 1).mean())}
        rows12.append({**base, "method": "R8 (SPEI-12 target)", **task_metrics("4class", cm.cls.values, pr.loc[pos].values)})
        for mth in REFS:
            rows12.append({**base, "method": mth, **task_metrics("4class", cm.cls.values, cm[mth].values),
                           "cut": str(tuple(int(c) for c in rc12[y])) if mth == "VHI tuned" else None})
    F12 = pd.DataFrame(rows12)
    W12 = F12.pivot(index="year", columns="method", values="macro_F1").rename(columns={"R8 (SPEI-12 target)": "R8"})
    b12, w12, p12 = pass_rule(W12[["R8"] + REFS])
    print(f"C3 scored ({time.time() - t1:.0f} s)", flush=True)
    L12 = ["C3 (DIFFERENT TARGET, NOT COMPARABLE TO SPEI-3): SPEI-12 classes (cuts -1.5/-1/-0.5, spei3.nc D, glo_spei, "
           "1991-2020 reference); R8 refitted on SPEI-12; references tuned to SPEI-12. 4-class macro F1 per fold:",
           W12[["R8"] + REFS].round(3).to_string(),
           "QWK means: " + ", ".join(f"{k} {v:.3f}" for k, v in F12.groupby("method").QWK.mean().items()),
           f"best reference: {b12} ({W12[b12].mean():.3f}); R8 {W12.R8.mean():.3f} ({W12.R8.mean() - W12[b12].mean():+.3f}); "
           f"better in {w12}/11 folds",
           f"pass rule (>= +0.03 and >= 2/3 of folds), different target, not comparable to SPEI-3: "
           f"{'PASSED' if p12 else 'not met'}", ""]

    # ---- write (summary last)
    F.to_csv(OUT["rescore_folds.csv"], index=False)
    Sdf.to_csv(OUT["seasonal.csv"], index=False)
    F12.to_csv(OUT["spei12_folds.csv"], index=False)
    txt = "\n".join(log + L1 + L2 + L4 + Ls + L12 + [f"run time {time.time() - T0:.0f} s"])
    OUT["rescore_summary.txt"].write_text(txt + "\n")
    print(txt)


T_INPUTS = time.time() - T0
if MODE == "run":
    assert not OUT["rescore_summary.txt"].exists()
    pd.set_option("display.width", 200)
    run()
else:
    selftest()
