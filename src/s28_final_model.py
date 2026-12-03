"""Final model (declared in docs/spec.md, "Final model", Thu 3 Dec): selection, freezing, one test scoring, products.

  python s28_final_model.py select    apply the declared selection rule to rounds 1-3 (E, E2, E3 tables) and compute
                                      the nested CV estimate of the whole selection -> outputs/tables/final_selection.*
  python s28_final_model.py freeze    fit the chosen configuration on all 11 training years, cut-offs from
                                      leave-one-year-out out-of-fold predictions -> outputs/models/final_model.{joblib,json},
                                      test-row predictions WITHOUT labels -> outputs/tables/final_test_predictions.csv
  python s28_final_model.py test      score the frozen predictions on the test years ONCE (refuses to run twice)
  python s28_final_model.py product   predicted SPEI-3 and class for every cell-month, April-October 2014-2026:
                                      outputs/tables/final_model_predictions.csv.gz and outputs/maps/model_*.tif

The frozen model is a plain dictionary (numpy arrays and lists), so it reloads without this code: every part is a
ridge regression on standardised inputs, score = sum of weight x part, class = digitize(score, cuts).
"""
import json
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd

MODE = sys.argv[1] if len(sys.argv) > 1 else "select"
sys.argv = [sys.argv[0], "lib"]                       # s27 builds its inputs and models, and runs no search
import s27_search as S                                # noqa: E402
from s13_eval import CLASSES, score_table             # noqa: E402

TAB, MODELS, MAPS = S.TAB, S.MODELS, S.ROOT / "outputs" / "maps"
ROUNDS = [("E_search", [f"S{i}" for i in range(1, 10)] + [f"M{i}" for i in range(1, 6)]),
          ("E2_search", [f"R{i}" for i in range(1, 9)]),
          ("E3_search", [f"T{i}" for i in range(1, 10)])]
ORDER = [c for _, cs in ROUNDS for c in cs]           # the declared listing order (ties go to the first)
FORBIDDEN = ["spei", "chirps", "era5", "precip", "soil", "sm_", "pet", "tmean", "terraclimate", "cls", "label"]
NAMES = ["şiddetli", "orta", "hafif", "kuraklık yok"]


def git_commit():
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=S.ROOT).stdout.strip()


# ---------------------------------------------------------------- the frozen model: plain parts
def fit_parts(name, D, fit):
    """Explicit fitted parts of a ridge configuration (R1-R8 family) on rows `fit` of D."""
    from sklearn.linear_model import Ridge
    prov = {"R1": S.FP, "R2": S.FP + S.FPP, "R3": S.FP}
    alpha = {"R1": 10.0, "R2": 10.0, "R3": 30.0}
    blends = {"R7": [("R1", 0.5), ("R6", 0.5)], "R8": [("R2", 0.5), ("R6", 0.5)]}
    if name in blends:
        return [dict(p, weight=p["weight"] * w) for sub, w in blends[name] for p in fit_parts(sub, D, fit)]
    if name in prov:                                  # province level: one row per year-month, target = mean SPEI-3
        cols = prov[name]
        P = D.groupby(["year", "month"]).agg(**{c: (c, "first") for c in cols})
        tgt = D.loc[fit].groupby(["year", "month"]).spei3.mean()
        A = P.loc[tgt.index, cols].to_numpy(float)
        level, y = "province-month", tgt.values
    elif name == "R6":                                # cell level
        cols = S.FC + S.FP
        A = D.loc[fit, cols].to_numpy(float)
        level, y, alpha[name] = "cell-month", D.spei3[fit].values, 10.0
    else:
        raise NotImplementedError(f"{name}: only the ridge family R1-R3, R6-R8 is frozen by this code")
    mu = np.nanmean(A, 0)
    A = np.where(np.isnan(A), mu, A)
    sd = A.std(0)
    sd = np.where(sd > 0, sd, 1)
    m = Ridge(alpha=alpha[name]).fit((A - mu) / sd, y)
    return [{"part": name, "level": level, "weight": 1.0, "alpha": alpha[name], "features": list(cols),
             "mean": mu, "sd": sd, "coef": m.coef_, "intercept": float(m.intercept_)}]


def predict_score(model, D):
    """Predicted SPEI-3 for the rows of D (needs the feature columns of every part)."""
    s = np.zeros(len(D))
    for p in model["parts"]:
        A = D[p["features"]].to_numpy(float)
        A = np.where(np.isnan(A), p["mean"], A)
        s += p["weight"] * (((A - p["mean"]) / p["sd"]) @ p["coef"] + p["intercept"])
    return s


def predict_class(model, D):
    return np.digitize(predict_score(model, D), model["cuts"])


# ---------------------------------------------------------------- select
if MODE == "select":
    inner = pd.concat([pd.read_csv(TAB / f"{r}_inner.csv") for r, _ in ROUNDS])
    outer = pd.concat([pd.read_csv(TAB / f"{r}_outer.csv") for r, _ in ROUNDS])
    assert sorted(inner.config.unique()) == sorted(ORDER) and len(inner) == 31 * 11 and len(outer) == 31 * 11
    own = outer.groupby("config")[["macro_F1", "QWK"]].mean().reindex(ORDER)
    top = own.macro_F1.max()
    chosen = next(c for c in ORDER if own.macro_F1[c] >= top - 0.001)    # ties within 0.001: listed first
    ref = pd.read_csv(TAB / "A_v2_cv_folds.csv").query("method == 'VHI tuned'").set_index("year")
    nest = []
    for y, g in inner.groupby("year"):
        g = g.set_index("config").inner_macro_F1.reindex(ORDER)
        b = g.max()
        pick = next(c for c in ORDER if g[c] >= b - 0.001)
        o = outer[(outer.year == y) & (outer.config == pick)].iloc[0]
        nest.append({"year": y, "selected": pick, "inner_macro_F1": g[pick], "macro_F1": o.macro_F1, "QWK": o.QWK,
                     "VHI_tuned": ref.macro_F1[y], "VHI_tuned_QWK": ref.QWK[y]})
    N = pd.DataFrame(nest)
    N.to_csv(TAB / "final_selection_nested.csv", index=False)
    own.to_csv(TAB / "final_selection_own.csv")
    wins = int((N.macro_F1 > N.VHI_tuned).sum())
    L = ["Final-model selection (s28_final_model.py select; rule declared in docs/spec.md, 'Final model')", "",
         f"candidates: {len(ORDER)} configurations from rounds 1-3",
         f"chosen: {chosen} (own leave-one-year-out macro F1 {own.macro_F1[chosen]:.4f}, QWK {own.QWK[chosen]:.4f}; "
         f"optimistic: it is the best of {len(ORDER)})",
         "top five by own score:", own.sort_values("macro_F1", ascending=False).head(5).round(4).to_string(), "",
         "honest estimate: nested selection over all 31 (each outer year picks the best inner score):",
         N.round(3).to_string(index=False), "",
         f"nested mean macro F1 {N.macro_F1.mean():.3f} (SD {N.macro_F1.std():.3f}), QWK {N.QWK.mean():.3f}; "
         f"VHI tuned {N.VHI_tuned.mean():.3f} / QWK {N.VHI_tuned_QWK.mean():.3f}; better in {wins}/11 folds",
         f"paired difference: mean {(N.macro_F1 - N.VHI_tuned).mean():+.3f}, "
         f"SE {(N.macro_F1 - N.VHI_tuned).std() / np.sqrt(11):.3f}"]
    txt = "\n".join(L)
    (TAB / "final_selection.txt").write_text(txt + "\n")
    (MODELS / "final_selection.json").write_text(json.dumps(
        {"chosen": chosen, "own_macro_F1": own.macro_F1[chosen], "own_QWK": own.QWK[chosen],
         "nested_macro_F1": N.macro_F1.mean(), "nested_QWK": N.QWK.mean(), "nested_wins": wins,
         "VHI_tuned_macro_F1": N.VHI_tuned.mean()}, indent=2))
    print(txt)

# ---------------------------------------------------------------- freeze
elif MODE == "freeze":
    sel = json.loads((MODELS / "final_selection.json").read_text())
    name = sel["chosen"]
    X = S.X.reset_index(drop=True)
    tr = (X.set == "train").values
    D = X.copy()
    D.loc[~tr, ["cls", "spei3"]] = np.nan              # test labels are never touched by the freeze
    years = [int(y) for y in S.YEARS]
    oof = np.full(len(D), np.nan)
    for j in years:                                    # out-of-fold scores for the cut-offs (as in fit_apply)
        pj = tr & (D.year == j).values
        oof[pj] = S.model_pred(name, D, tr & (D.year != j).values, pj)
    cuts = S.tune(oof[tr], D.cls.values[tr].astype(int))
    model = {"name": "ÇORAK final model", "config": name, "parts": fit_parts(name, D, tr), "cuts": cuts,
             "classes": {i: n for i, n in enumerate(NAMES)}, "training_years": years,
             "training_rows": int(tr.sum()), "label": "SPEI-3 class (labels_cell_month.csv), 0 severe .. 3 none",
             "selection": sel}
    # the explicit parts must give exactly what the search code gives
    ref_score = S.model_pred(name, D, tr, np.ones(len(D), bool))
    assert np.allclose(predict_score(model, D), ref_score, atol=1e-9), "frozen parts differ from s27.model_pred"
    feats = sorted({f for p in model["parts"] for f in p["features"]})
    bad = [f for f in feats if any(b in f.lower() for b in FORBIDDEN)]
    assert not bad, bad
    rng = np.random.default_rng(0)
    chk = rng.choice(np.flatnonzero(tr), 200, replace=False)
    model["check"] = {"inputs": D.loc[chk, feats].reset_index(drop=True), "score": predict_score(model, D.iloc[chk]),
                      "class": predict_class(model, D.iloc[chk])}
    model["code_commit"] = git_commit()
    model["frozen_at"] = time.strftime("%Y-%m-%d %H:%M %z")
    joblib.dump(model, MODELS / "final_model.joblib")
    te = ~tr
    P = D.loc[te, ["cell_id", "year", "month", "set"]].assign(score=predict_score(model, D[te]),
                                                             pred=predict_class(model, D[te]))
    P.to_csv(TAB / "final_test_predictions.csv", index=False)
    js = {k: v for k, v in model.items() if k not in ("parts", "check")}
    js["cuts"] = [float(c) for c in cuts]
    js["features"] = feats
    js["parts"] = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()} for p in model["parts"]]
    js["cv"] = {"own_LOYO_macro_F1": sel["own_macro_F1"], "nested_macro_F1": sel["nested_macro_F1"],
                "nested_QWK": sel["nested_QWK"], "VHI_tuned_macro_F1": sel["VHI_tuned_macro_F1"]}
    js["test_predictions"] = "outputs/tables/final_test_predictions.csv (no labels; scored once by `test`)"
    (MODELS / "final_model.json").write_text(json.dumps(js, indent=2, ensure_ascii=False))
    print(f"frozen {name}: {len(model['parts'])} parts, features {len(feats)}, cuts {np.round(cuts, 3)}; "
          f"test-row predictions {len(P)} (sets {P.set.value_counts().to_dict()}), class counts "
          f"{np.bincount(P.pred, minlength=4).tolist()}")

# ---------------------------------------------------------------- test, once
elif MODE == "test":
    out = TAB / "final_test_scores.csv"
    if out.exists():
        sys.exit(f"{out.name} exists: the test years were already scored once; nothing is run again")
    model = joblib.load(MODELS / "final_model.joblib")
    P = pd.read_csv(TAB / "final_test_predictions.csv")
    X = S.X[S.X.set != "train"]
    lab = X[["cell_id", "year", "month", "cls", "spei3"]]
    cm = P.merge(lab, on=["cell_id", "year", "month"], how="left", validate="1:1")
    assert cm.cls.notna().all() and len(cm) == len(P)
    cm["cls"] = cm.cls.astype(int)
    cm = cm[cm.set.isin(["temporal test", "strict test"])]
    sc = score_table(cm, f"final model ({model['config']})")
    base = pd.read_csv(TAB / "baseline_scores.csv")
    base = base[base.method.isin(["VHI Kogan", "VHI tuned"]) & base.set.isin(["temporal test", "strict test"])]
    tab = pd.concat([sc, base[sc.columns.intersection(base.columns)]], ignore_index=True)
    for s_ in ["temporal test", "strict test"]:
        n_m = tab[(tab.set == s_)].n_cell_months.unique()
        assert len(n_m) == 1, f"{s_}: the methods are not scored on the same cell-months {n_m}"
    tab.to_csv(out, index=False)
    m = cm[cm.set == "temporal test"].groupby(["year", "month"]).agg(
        n=("cls", "size"), true_spei3=("spei3", "mean"), pred_spei3=("score", "mean"),
        true_modal=("cls", lambda q: q.value_counts().idxmax()), pred_modal=("pred", lambda q: q.value_counts().idxmax())).reset_index()
    acc = cm[cm.set == "temporal test"].assign(ok=lambda q: q.cls == q.pred).groupby(["year", "month"]).ok.mean()
    m["accuracy"] = acc.values
    m.to_csv(TAB / "final_test_months.csv", index=False)
    cols = ["method", "set", "n_cell_months", "macro_F1", "F1_lo", "F1_hi", "QWK", "QWK_lo", "QWK_hi", "accuracy"]
    L = [f"Final model on the test years, scored ONCE ({time.strftime('%Y-%m-%d %H:%M')}; model frozen at "
         f"{model['frozen_at']}, code {model['code_commit'][:7]})", "",
         tab[cols].round(3).to_string(index=False), "",
         "per month, temporal test (training cells x 2021-22); classes 0 severe .. 3 none:",
         m.round(2).to_string(index=False)]
    txt = "\n".join(L)
    (TAB / "final_test.txt").write_text(txt + "\n")
    print(txt)

else:
    sys.exit(f"unknown mode {MODE}")
