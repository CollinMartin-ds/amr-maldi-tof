"""Nested-CV tuning of the Weis et al. (2022) baselines, as notebooks/02_weis2022_tuning_colab, with one fix.

Same as notebook 02: dev set only; outer StratifiedGroupKFold(5, shuffle=True, random_state=0); the same models,
pipelines and grids; inner 5-fold GridSearchCV scored by AUROC; per outer fold the best setting is refitted on the
training part and scored on the held-out part.
Fix: the inner folds are grouped too (StratifiedGroupKFold by the npz "group" column), so hyperparameters are never
chosen on spectra from a patient (v3) or case (v2) that is also in the inner training part. Notebook 02 used plain
cv=5 inside, which let repeat spectra of one case sit on both sides of the inner split.

Outputs (results/weis2022_<version>/DRIAMS-A/, same format as weis2022_v2):
  folds/<pair>_<model>_<k>.json   out-of-fold y and p, metrics, chosen setting, inner AUROC of every setting
  cv_results.csv                  mean and sd over the outer folds
  chosen_params.csv               chosen setting per outer fold
  frozen_params.csv               one setting per pair and model for RQ (b)/(c): the setting chosen in most outer
                                  folds, ties broken by mean inner AUROC
  test_results.csv                only with --evaluate-test: frozen setting refitted on the whole dev set, scored once
                                  on the locked test set (with bootstrap 95% CIs). Do this once, at the very end.

Usage (repo root):
  PYTHONPATH=src python -m amr.tune                     # small grid (default), resumes finished folds
  PYTHONPATH=src python -m amr.tune --grid full         # the paper's full grid (about a day on a laptop)
  PYTHONPATH=src python -m amr.tune --max-dev 600 --models prior logreg   # quick smoke test, own folder
  PYTHONPATH=src python -m amr.tune --summary-only      # rebuild the csv files from folds/
  PYTHONPATH=src python -m amr.tune --evaluate-test     # final, once
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier  # noqa: F401

from amr.mlp import MLP64
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from amr.config import A_DIR, BASELINE_DIR, MLP_MAX_ITER, ROOT, VERSION

warnings.filterwarnings("ignore")
PAIRS = ["S_aureus_oxacillin", "E_coli_ceftriaxone", "K_pneumoniae_ceftriaxone"]
N_FOLDS, INNER_FOLDS, SEED, SPECIFICITY = 5, 5, 0, 0.90
SCALERS = ["passthrough", StandardScaler()]
# Small grid (default): only the region every earlier search ended in. In v2 (and the v3 folds run with the full
# grid) LightGBM always chose learning_rate 0.1 with 200 trees, LogReg a scaled model with C 0.001-0.1 or no
# penalty, and the MLP one of two shapes (we keep the smaller one, (256, 64), standardised, 200 epochs:
# the larger network took 45+ min per fold, and the unscaled one diverged). 6 settings instead of 86, 3 inner folds instead of 5. Folds already finished with the full grid are kept (each fold JSON records its grid).
GRIDS_SMALL = {
    "prior": [{}],
    "logreg": [{"scaler": [StandardScaler()], "model__C": [1e-3, 1e-1], "model__penalty": ["l2"]},
               {"scaler": [StandardScaler()], "model__C": [1e-1], "model__penalty": ["l1"]}],
    "lightgbm": [{"model__boosting_type": ["gbdt", "goss"], "model__n_estimators": [200],
                  "model__learning_rate": [0.1]}],
    # one setting, no inner search. Standardised: on the raw intensities (~1e-3) the MLP diverged on the full data
    # ("non-finite parameter weights") once the larger network and longer training were dropped.
    "mlp": [{"scaler": [StandardScaler()], "model__hidden_layer_sizes": [(256, 64)],
             "model__activation": ["relu"], "model__alpha": [1e-4]}],
}
INNER_FOLDS_SMALL = 3

GRIDS = {  # identical to notebook 02 (--grid full)
    "prior": [{}],
    "logreg": [{"scaler": SCALERS, "model__C": 10.0 ** np.arange(-3, 4), "model__penalty": ["l1", "l2"]},
               {"scaler": SCALERS, "model__penalty": [None]}],
    "lightgbm": [{"model__boosting_type": ["gbdt", "dart", "goss"],
                  "model__n_estimators": [25, 50, 100, 200],
                  "model__learning_rate": 10.0 ** np.arange(-3, 1)}],
    "mlp": [{"scaler": SCALERS,
             "model__hidden_layer_sizes": [(512, 256, 128), (512, 128, 64), (256, 64), (256, 128)],
             "model__activation": ["relu"], "model__alpha": [1e-4]}],
}


# ----------------------------------------------------------------------------- metrics (as notebook 02)
def ece(y, p, n_bins=10):
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    return float(sum((bins == b).mean() * abs(y[bins == b].mean() - p[bins == b].mean())
                     for b in range(n_bins) if (bins == b).any()))


def sens_at_spec(y, p, spec=SPECIFICITY):
    fpr, tpr, _ = roc_curve(y, p)
    return float(tpr[(1 - fpr) >= spec].max())


def evaluate(y, p):
    return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p), "sens_at_spec": sens_at_spec(y, p),
            "brier": brier_score_loss(y, p), "ece": ece(y, p), "prevalence": float(y.mean())}


def bootstrap_ci(y, p, metric, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    s = [metric(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n)) if len(set(y[i])) == 2]
    return np.percentile(s, [2.5, 97.5]).round(3).tolist()


# ----------------------------------------------------------------------------- models
def make_pipeline(name):
    if name == "lightgbm":  # no scaler in their LightGBM pipeline
        return Pipeline([("model", lgb.LGBMClassifier(class_weight="balanced", n_jobs=1, random_state=SEED, verbose=-1))])
    model = (LogisticRegression(solver="saga", max_iter=500, class_weight="balanced", random_state=SEED)
             if name == "logreg" else MLP64(solver="adam", max_iter=MLP_MAX_ITER, random_state=SEED))
    return Pipeline([("scaler", "passthrough"), ("model", model)])


def canon(params):
    """Readable, comparable form of a grid setting: {'C': 0.1, 'penalty': 'l1', 'scaler': 'StandardScaler'}."""
    out = {}
    for k, v in params.items():
        k = k.replace("model__", "")
        if k == "scaler":
            v = "none" if isinstance(v, str) else type(v).__name__
        elif isinstance(v, (np.floating, float)):
            v = float(v)
        elif isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, tuple):
            v = list(v)
        out[k] = v
    return json.dumps(out, sort_keys=True)


def to_pipeline_params(setting):
    s = json.loads(setting)
    out = {}
    for k, v in s.items():
        if k == "scaler":
            out["scaler"] = StandardScaler() if v == "StandardScaler" else "passthrough"
        else:
            out[f"model__{k}"] = tuple(v) if isinstance(v, list) else v
    return out


def tune_and_fit(name, X, y, g, seed, n_jobs, grids=GRIDS, inner_folds=INNER_FOLDS):
    if name == "prior":
        return DummyClassifier(strategy="prior").fit(X, y), "{}", []
    if sum(np.prod([len(v) for v in g.values()]) for g in grids[name]) == 1:   # a single setting: nothing to tune
        setting = {k: v[0] for k, v in grids[name][0].items()}
        model = make_pipeline(name).set_params(**setting).fit(X, y)
        return model, canon(setting), [[canon(setting), None]]
    inner = StratifiedGroupKFold(inner_folds, shuffle=True, random_state=seed)
    search = GridSearchCV(make_pipeline(name), grids[name], scoring="roc_auc", cv=inner, n_jobs=n_jobs,
                          error_score=np.nan, verbose=1)
    search.fit(X, y, groups=g)
    scores = [[canon(p), None if np.isnan(s) else float(s)]
              for p, s in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"])]
    return search.best_estimator_, canon(search.best_params_), scores


# ----------------------------------------------------------------------------- data
def load(pair, max_dev=None):
    z = np.load(A_DIR / f"{pair}.npz", allow_pickle=False)
    d = pd.DataFrame({k: z[k].astype(str) for k in ["year", "code", "group", "fold"]})
    d["y"] = z["y"].astype(int)
    assert not set(d.group[d.fold == "dev"]) & set(d.group[d.fold == "test"]), f"{pair}: group in dev and test"
    if max_dev:  # keep whole groups until the cap (quick runs only)
        groups = d.group[d.fold == "dev"].drop_duplicates().sample(frac=1, random_state=SEED)
        n = d[d.fold == "dev"].groupby("group").size()[groups].cumsum()
        d.loc[(d.fold == "dev") & ~d.group.isin(n[n <= max_dev].index), "fold"] = "unused"
    return z["X"].astype(np.float32), d


# ----------------------------------------------------------------------------- run and summarise
def run(pairs, models, out, n_jobs, max_dev, grid="small"):
    grids, inner_folds = (GRIDS_SMALL, INNER_FOLDS_SMALL) if grid == "small" else (GRIDS, INNER_FOLDS)
    (out / "folds").mkdir(parents=True, exist_ok=True)
    for pair in pairs:
        X_all, d = load(pair, max_dev)
        dev = d[d.fold == "dev"]
        X, y, g = X_all[dev.index.to_numpy()], dev.y.to_numpy(), dev.group.to_numpy()
        folds = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, y, g))
        print(f"\n{pair}: {len(y)} dev spectra, {len(set(g))} groups, {y.mean():.1%} resistant", flush=True)
        for name in models:
            for k, (tr, va) in enumerate(folds):
                f = out / "folds" / f"{pair}_{name}_{k}.json"
                if f.exists():
                    print(f"  {name:8s} fold {k}: already done, skipped", flush=True)
                    continue
                assert not set(g[tr]) & set(g[va])
                t0 = time.time()
                model, best, scores = tune_and_fit(name, X[tr], y[tr], g[tr], SEED + k, n_jobs, grids, inner_folds)
                p = model.predict_proba(X[va])[:, 1]
                r = {"pair": pair, "model": name, "fold": k, "params": best, **evaluate(y[va], p),
                     "y": y[va].tolist(), "p": p.tolist(), "grid_scores": scores, "inner_cv": "grouped",
                     "grid": grid, "inner_folds": inner_folds}
                f.write_text(json.dumps(r))
                print(f"  {name:8s} fold {k}: AUROC {r['auroc']:.3f}  AUPRC {r['auprc']:.3f}  {best}  "
                      f"({time.time() - t0:.0f}s)", flush=True)


def summarise(out):
    res = pd.DataFrame([json.loads(f.read_text()) for f in sorted((out / "folds").glob("*.json"))])
    if res.empty:
        return print("no finished folds yet")
    order = {p: i for i, p in enumerate(PAIRS)}, {m: i for i, m in enumerate(GRIDS)}
    res = res.sort_values(["pair", "model", "fold"], key=lambda s: s.map(order[0]) if s.name == "pair"
                          else s.map(order[1]) if s.name == "model" else s)
    metrics = ["auroc", "auprc", "sens_at_spec", "brier", "ece"]
    res.groupby(["pair", "model"], sort=False)[metrics + ["prevalence"]].agg(["mean", "std"]).to_csv(out / "cv_results.csv")
    res[res.model != "prior"].pivot_table(index=["pair", "model"], columns="fold", values="params", aggfunc="first",
                                          sort=False).to_csv(out / "chosen_params.csv")
    rows = []
    for (pair, model), r in res[res.model != "prior"].groupby(["pair", "model"], sort=False):
        inner = pd.DataFrame([(s, a) for gs in r.grid_scores for s, a in gs], columns=["setting", "auroc"])
        inner_mean = inner.groupby("setting").auroc.mean()
        votes = r.params.value_counts()
        tied = votes[votes == votes.max()].index
        best = max(tied, key=lambda s: inner_mean.get(s, -1))
        s = json.loads(best)
        rows.append({"pair": pair, "model": model, "scaler": s.get("scaler", ""), "penalty": s.get("penalty", ""),
                     "C": s.get("C", ""), "boosting_type": s.get("boosting_type", ""),
                     "learning_rate": s.get("learning_rate", ""), "n_estimators": s.get("n_estimators", ""),
                     "hidden_layer_sizes": str(tuple(s["hidden_layer_sizes"])) if "hidden_layer_sizes" in s else "",
                     "activation": s.get("activation", ""), "alpha": s.get("alpha", ""),
                     "inner_auroc": round(inner_mean[best], 3), "outer_folds_choosing_it": f"{votes[best]}/{len(r)}",
                     "outer_auroc_mean": round(r.auroc.mean(), 3), "outer_auroc_std": round(r.auroc.std(), 3)})
    fz = pd.DataFrame(rows)
    if VERSION != "v2" and "penalty" in fz:  # notebook-02 convention: an unpenalised logreg has an empty penalty
        fz["penalty"] = fz.penalty.replace({None: ""})
    fz.to_csv(out / "frozen_params.csv", index=False)
    print(res.groupby(["pair", "model"], sort=False)[["auroc", "auprc"]].agg(["mean", "std"]).round(3).to_string())
    print(f"\n{len(res)} folds summarised in {out}")


def evaluate_test(out, pairs, n_jobs):
    fz = pd.read_csv(out / "frozen_params.csv", keep_default_na=False)
    rows = []
    for pair in pairs:
        X_all, d = load(pair)
        dev, test = d[d.fold == "dev"], d[d.fold == "test"]
        Xd, yd, Xt, yt = X_all[dev.index.to_numpy()], dev.y.to_numpy(), X_all[test.index.to_numpy()], test.y.to_numpy()
        for name in ["prior"] + [m for m in GRIDS if m in set(fz.model)]:
            if name == "prior":
                model, setting = DummyClassifier(strategy="prior"), "{}"
            else:
                r = fz[(fz.pair == pair) & (fz.model == name)].iloc[0]
                s = {k: r[k] for k in ["scaler", "penalty", "C", "boosting_type", "learning_rate", "n_estimators",
                                       "hidden_layer_sizes", "activation", "alpha"] if r[k] != ""}
                for k in ["C", "learning_rate", "alpha"]:
                    if k in s:
                        s[k] = float(s[k])
                if "n_estimators" in s:
                    s["n_estimators"] = int(float(s["n_estimators"]))
                if "hidden_layer_sizes" in s:
                    s["hidden_layer_sizes"] = list(eval(s["hidden_layer_sizes"]))
                if name == "logreg" and "penalty" not in s:
                    s["penalty"] = None
                setting = json.dumps(s, sort_keys=True)
                model = make_pipeline(name).set_params(**to_pipeline_params(setting))
            p = model.fit(Xd, yd).predict_proba(Xt)[:, 1]
            row = {"pair": pair, "model": name, "n": len(yt), "n_resistant": int(yt.sum()), "params": setting,
                   **evaluate(yt, p), "auroc_ci": bootstrap_ci(yt, p, roc_auc_score),
                   "auprc_ci": bootstrap_ci(yt, p, average_precision_score)}
            rows.append(row)
            print(f"{pair:26s} {name:8s} AUROC {row['auroc']:.3f} {row['auroc_ci']}  AUPRC {row['auprc']:.3f} "
                  f"{row['auprc_ci']}", flush=True)
    pd.DataFrame(rows).to_csv(out / "test_results.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", default=PAIRS)
    ap.add_argument("--models", nargs="+", default=list(GRIDS))
    ap.add_argument("--n-jobs", type=int, default=-1, help="parallel fits in each grid search")
    ap.add_argument("--max-dev", type=int, default=None, help="quick run on at most this many dev spectra")
    ap.add_argument("--grid", choices=["small", "full"], default="small",
                    help="small (default): 9 settings, 3 inner folds; full: the 86-setting grid of Weis et al., 5 inner folds")
    ap.add_argument("--out", default=None, help=f"default {BASELINE_DIR.relative_to(ROOT)}")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--evaluate-test", action="store_true", help="score the frozen settings on the locked test set")
    a = ap.parse_args()
    out = Path(a.out) if a.out else (BASELINE_DIR if not a.max_dev else
                                    BASELINE_DIR.parent.parent / f"weis2022_{VERSION}_max{a.max_dev}" / "DRIAMS-A")
    if VERSION == "v2" and out == BASELINE_DIR and not (a.summary_only or a.evaluate_test):
        raise SystemExit("refusing to overwrite results/weis2022_v2; set AMR_VERSION=v3 or pass --out")
    out.mkdir(parents=True, exist_ok=True)
    if a.evaluate_test:
        return evaluate_test(out, a.pairs, a.n_jobs)
    if not a.summary_only:
        cfg = {"version": VERSION, "data_dir": str(A_DIR.relative_to(ROOT)), "n_folds": N_FOLDS,
               "inner_folds": f"StratifiedGroupKFold({INNER_FOLDS}, shuffle=True, random_state=SEED + k)",
               "seed": SEED, "max_dev": a.max_dev, "grid": a.grid,
               "grids": GRIDS_SMALL if a.grid == "small" else GRIDS, "protocol": "weis, grouped inner CV",
               "note": "fold JSONs record which grid they used; folds finished earlier with the full grid are kept"}
        cfg["inner_folds"] = (f"StratifiedGroupKFold({INNER_FOLDS_SMALL if a.grid == 'small' else INNER_FOLDS}, "
                              "shuffle=True, random_state=SEED + k)")
        (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
        run(a.pairs, a.models, out, a.n_jobs, a.max_dev, a.grid)
    summarise(out)


if __name__ == "__main__":
    main()
