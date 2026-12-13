"""RQ (b): one model per species-drug pair vs. one shared model for all pairs.

Per-pair models   = the tuned Weis et al. (2022) baselines in results/weis2022_v2 (not retrained here;
                    their saved out-of-fold predictions are reused). If this machine's scikit-learn rebuilds
                    different folds, the per-pair models are refitted with their frozen v2 hyperparameters on
                    the same folds instead, so the comparison is always paired (reported in the table).
Shared models     = one model trained on the dev spectra of all 3 pairs together, with one-hot species
                    (S. aureus / E. coli / K. pneumoniae) and drug (oxacillin / ceftriaxone) features
                    appended to the 6000 bins. Scored on each pair's own held-out fold.

Same evaluation as the baselines: DRIAMS-A dev set, outer 5-fold StratifiedGroupKFold(shuffle=True,
random_state=0) per pair, grouped by case_no. Fold k of the shared model trains on the union of every
pair's training part of fold k, so no held-out spectrum is ever seen in training. The locked test set is
not touched.

Tuning (kept light but fair, inside each outer fold, on a grouped 20% inner hold-out of the training part):
  lgbm   : n_estimators in {100, 200, 400} (one 400-tree fit, scored at each size), learning_rate 0.1
  logreg : L2, C in {1e-3, 1e-2, 1e-1}, StandardScaler
  mlp    : fixed (256, 64), alpha 1e-4, StandardScaler on the one-hot block only (bins are left as is, as in v2)

Usage (from the repo root):
  PYTHONPATH=src python -m amr.rqb                 # all models, resumes finished folds
  PYTHONPATH=src python -m amr.rqb --tables-only   # rebuild the comparison table
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier  # noqa: F401

from amr.mlp import MLP64
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PAIRS = ["S_aureus_oxacillin", "E_coli_ceftriaxone", "K_pneumoniae_ceftriaxone"]
SPECIES = {"S_aureus_oxacillin": 0, "E_coli_ceftriaxone": 1, "K_pneumoniae_ceftriaxone": 2}
DRUG = {"S_aureus_oxacillin": 0, "E_coli_ceftriaxone": 1, "K_pneumoniae_ceftriaxone": 1}
N_FOLDS, SEED = 5, 0
from amr.config import A_DIR, MLP_MAX_ITER, ROOT, VERSION, results_dir  # AMR_VERSION, default v3
from amr.config import BASELINE_DIR as V2_DIR  # tuned per-pair baselines of the active version (name kept from v2)
SOURCE_NAME = {"refit_frozen_v2_params": "refit with tuned settings"}  # older fold files
V2_NAME = {"lgbm": "lightgbm", "logreg": "logreg", "mlp": "mlp"}


# ----------------------------------------------------------------------------- data and folds
def load_dev(pair):
    z = np.load(A_DIR / f"{pair}.npz", allow_pickle=False)
    d = pd.DataFrame({k: z[k] for k in ["year", "code", "group", "y", "fold"]})
    dev = (d.fold == "dev").to_numpy()
    return z["X"][dev].astype(np.float32), d.y.to_numpy()[dev].astype(int), d.group.to_numpy()[dev].astype(str)


def outer_folds(y, groups):
    """Exactly the outer folds of notebooks/weis2022_tuning_colab."""
    return list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, groups))


def task_features(pair, n):
    f = np.zeros((n, 5), np.float32)
    f[:, SPECIES[pair]] = 1
    f[:, 3 + DRUG[pair]] = 1
    return f


def check_no_case_overlap(pair, groups, folds):
    for k, (tr, va) in enumerate(folds):
        both = set(groups[tr]) & set(groups[va])
        if both:
            raise RuntimeError(f"{pair} fold {k}: {len(both)} cases in both train and validation (leakage)")


def folds_match_baseline(pair, y, folds):
    for k, (_, va) in enumerate(folds):
        r = json.loads((V2_DIR / "folds" / f"{pair}_lightgbm_{k}.json").read_text())
        if not np.array_equal(np.asarray(r["y"]), y[va]):
            return False
    return True


def per_pair_frozen(pair, name, X, y, tr, va):
    """Fallback when the v2 folds cannot be rebuilt (other scikit-learn version): refit the per-pair model
    with its frozen v2 hyperparameters on exactly the same folds as the shared model."""
    from amr.rqc import load_params, make_model
    return make_model(name, load_params()[pair][name]).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]


# ----------------------------------------------------------------------------- models
QUICK = False  # set by --quick: fixed settings, no inner tuning fits (LightGBM 200 trees, LogReg C=0.01)


def fit_shared(name, X, y, g):
    """Tune on a grouped inner hold-out, then refit on all of X. Returns (model, chosen setting, inner AUROCs).
    With QUICK, the setting is fixed (the middle of the grid) and only the final model is fitted."""
    if QUICK and name == "lgbm":
        base = dict(class_weight="balanced", learning_rate=0.1, random_state=SEED, verbose=-1, n_jobs=-1,
                    deterministic=True, force_row_wise=True)
        return lgb.LGBMClassifier(n_estimators=200, **base).fit(X, y), {"n_estimators": 200, "quick": True}, {}
    if QUICK and name == "logreg":
        m = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(
            C=1e-2, penalty="l2", solver="saga", max_iter=500, class_weight="balanced", random_state=SEED))])
        return m.fit(X, y), {"C": 1e-2, "quick": True}, {}
    tr, va = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(X, y, g))
    if name == "lgbm":
        base = dict(class_weight="balanced", learning_rate=0.1, random_state=SEED, verbose=-1, n_jobs=-1,
                    deterministic=True, force_row_wise=True)
        m = lgb.LGBMClassifier(n_estimators=400, **base).fit(X[tr], y[tr])
        scores = {n: roc_auc_score(y[va], m.predict_proba(X[va], num_iteration=n)[:, 1]) for n in (100, 200, 400)}
        best = max(scores, key=scores.get)
        return lgb.LGBMClassifier(n_estimators=best, **base).fit(X, y), {"n_estimators": best}, scores
    if name == "logreg":
        def make(C):
            return Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(
                C=C, penalty="l2", solver="saga", max_iter=500, class_weight="balanced", random_state=SEED))])
        scores = {C: roc_auc_score(y[va], make(C).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]) for C in (1e-3, 1e-2, 1e-1)}
        best = max(scores, key=scores.get)
        return make(best).fit(X, y), {"C": best}, scores
    # mlp: fixed architecture; scale only the 5 task columns so they are on the bins' scale
    # v3: standardise all inputs, as the v3 per-pair MLP does (unscaled MLPs diverged); v2: bins left as they are
    scale = Pipeline([("scaler", StandardScaler() if VERSION != "v2" else _TaskScaler()), ("model", MLP64(
        hidden_layer_sizes=(256, 64), alpha=1e-4, max_iter=MLP_MAX_ITER, random_state=SEED))])
    return scale.fit(X, y), {"hidden_layer_sizes": (256, 64)}, {}


class _TaskScaler:
    """Leave the 6000 bins untouched (as in v2) and give the 5 one-hot task columns the bins' typical size."""
    def fit(self, X, y=None):
        self.s = float(np.percentile(X[:, :-5][X[:, :-5] > 0], 99)) if (X[:, :-5] > 0).any() else 1.0
        return self

    def transform(self, X):
        X = X.copy()
        X[:, -5:] *= self.s
        return X

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def get_params(self, deep=True):
        return {}

    def set_params(self, **p):
        return self


# ----------------------------------------------------------------------------- main
def run(models, out, redo=False):
    (out / "folds").mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    for pair in PAIRS:
        X, y, g = load_dev(pair)
        folds = outer_folds(y, g)
        check_no_case_overlap(pair, g, folds)
        match = folds_match_baseline(pair, y, folds)
        data[pair] = (X, y, g, folds)
        print(f"{pair}: {len(y)} dev spectra, {y.mean():.1%} resistant; no case in both train and validation; "
              f"folds {'match' if match else 'DO NOT match'} results/weis2022_v2"
              f"{'' if match else ' -> per-pair models are refitted with frozen v2 hyperparameters'}", flush=True)
        (out / f"folds_match_baseline_{pair}.txt").write_text(str(match))

    for name in models:
        for k in range(N_FOLDS):
            f = out / "folds" / f"{name}_{k}.json"
            if f.exists() and not redo:
                print(f"  {name:6s} fold {k}: already done, skipped", flush=True)
                continue
            t0 = time.time()
            Xtr = np.vstack([np.hstack([data[p][0][data[p][3][k][0]], task_features(p, len(data[p][3][k][0]))]) for p in PAIRS])
            ytr = np.concatenate([data[p][1][data[p][3][k][0]] for p in PAIRS])
            gtr = np.concatenate([np.char.add(f"{p}:", data[p][2][data[p][3][k][0]]) for p in PAIRS])
            model, best, inner = fit_shared(name, Xtr, ytr, gtr)
            res = {"model": name, "fold": k, "chosen": {k2: (float(v) if isinstance(v, (int, float)) else v) for k2, v in best.items()},
                   "inner_auroc": {str(a): b for a, b in inner.items()}, "n_train": int(len(ytr)), "pairs": {}}
            msg = []
            for p in PAIRS:
                X, y, _, folds = data[p]
                va = folds[k][1]
                prob = model.predict_proba(np.hstack([X[va], task_features(p, len(va))]))[:, 1]
                res["pairs"][p] = {"y": y[va].tolist(), "p": prob.tolist(),
                                   "auroc": roc_auc_score(y[va], prob), "auprc": average_precision_score(y[va], prob)}
                if (out / f"folds_match_baseline_{p}.txt").read_text() == "False":
                    pp = per_pair_frozen(p, name, X, y, folds[k][0], va)
                    res["pairs"][p]["per_pair"] = {"source": "refit with tuned settings", "p": pp.tolist(),
                                                   "auroc": roc_auc_score(y[va], pp), "auprc": average_precision_score(y[va], pp)}
                msg.append(f"{p.split('_')[0][:2]} {res['pairs'][p]['auroc']:.3f}")
            f.write_text(json.dumps(res))
            print(f"  {name:6s} fold {k}: shared AUROC  " + " | ".join(msg) + f"   {best}  ({time.time() - t0:.0f}s)", flush=True)
    build_table(out)


def build_table(out):
    rows = []
    for f in sorted((out / "folds").glob("*.json")):
        r = json.loads(f.read_text())
        for p, s in r["pairs"].items():
            v2 = s.get("per_pair") or json.loads((V2_DIR / "folds" / f"{p}_{V2_NAME[r['model']]}_{r['fold']}.json").read_text())
            rows.append({"pair": p, "model": r["model"], "fold": r["fold"],
                         "per_pair_source": SOURCE_NAME.get(v2.get("source"), v2.get("source", "tuned baseline (nested CV)")),
                         "per_pair_auroc": v2["auroc"], "shared_auroc": s["auroc"],
                         "per_pair_auprc": v2["auprc"], "shared_auprc": s["auprc"]})
    if not rows:
        return
    d = pd.DataFrame(rows)
    d["d_auroc"] = d.shared_auroc - d.per_pair_auroc
    d["d_auprc"] = d.shared_auprc - d.per_pair_auprc
    d.to_csv(out / "rqb_per_fold.csv", index=False)
    g = d.groupby(["pair", "model"])
    fmt = lambda s: f"{s.mean():.3f} ± {s.std():.3f}"
    t = pd.DataFrame({
        "folds": g.size(), "per-pair source": g.per_pair_source.first(),
        "per-pair AUROC": g.per_pair_auroc.agg(fmt), "shared AUROC": g.shared_auroc.agg(fmt),
        "Δ AUROC (shared - per-pair)": g.d_auroc.agg(lambda s: f"{s.mean():+.3f} ± {s.std():.3f}"),
        "shared better (folds)": g.d_auroc.agg(lambda s: f"{(s > 0).sum()}/{len(s)}"),
        "per-pair AUPRC": g.per_pair_auprc.agg(fmt), "shared AUPRC": g.shared_auprc.agg(fmt),
        "Δ AUPRC": g.d_auprc.agg(lambda s: f"{s.mean():+.3f} ± {s.std():.3f}"),
    })
    t.to_csv(out / "table_rqb.csv")
    print("\n" + t.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lgbm", "logreg", "mlp"])
    ap.add_argument("--out", default=str(results_dir("rqB")))
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help="no inner tuning for the shared model: LightGBM 200 trees, LogReg C=0.01 (MLP is fixed anyway)")
    a = ap.parse_args()
    global QUICK
    QUICK = a.quick
    out = Path(a.out)
    if a.tables_only:
        return build_table(out)
    run(a.models, out, a.redo)


if __name__ == "__main__":
    main()
