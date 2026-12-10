"""RQ (c): generalisation over time and across hospitals.

One implementation produces every RQ (c) number, so the shift table, the
per-hospital table and the recovery table all come from the same fitted models.

Models and hyperparameters are exactly the tuned Weis et al. (2022) setup from
notebooks/02_weis2022_tuning_colab.ipynb (results/weis2022_v2/DRIAMS-A/frozen_params.csv):
sklearn LogisticRegression (saga), LightGBM, and sklearn MLPClassifier. No PyTorch MLP.

Shifts (same definitions as the first RQ (c) pass):
  temporal   : train DRIAMS-A 2015-2017 -> test DRIAMS-A 2018
  cross_site : train DRIAMS-A 2018      -> test DRIAMS-B/C/D 2018
  combined   : train DRIAMS-A 2015-2017 -> test DRIAMS-B/C/D 2018

Recovery methods (all scored on the same 80% evaluation part of the target data):
  0_zero_shot     source model, no adaptation
  1_zscore        per-site feature standardisation (unsupervised)
  2_finetune      source model updated with k labelled target spectra
  3_target_only   model trained on the k target spectra only
LightGBM fine-tuning / target-only use min_child_samples=3 (default 20 cannot split on 25 samples).

Usage (from the repo root):
  PYTHONPATH=src python -m amr.rqc --shifts temporal
  PYTHONPATH=src python -m amr.rqc                       # everything (~30-60 min on a laptop)
  PYTHONPATH=src python -m amr.rqc --tables-only         # rebuild tables from results/rqC/long/
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from amr.metrics import bootstrap_ci

PAIRS = ["S_aureus_oxacillin", "E_coli_ceftriaxone", "K_pneumoniae_ceftriaxone"]
MODELS = ["lgbm", "logreg", "mlp"]
SEED = 0
ROOT = Path(__file__).resolve().parents[2]
A_DIR = ROOT / "data/processed/DRIAMS-A"
XSITE_DIR = ROOT / "data"  # *_cross_site.npz with the DRIAMS-B/C/D 2018 test sets
PARAMS_CSV = ROOT / "results/weis2022_v2/DRIAMS-A/frozen_params.csv"
SMALL_LEAF = 3  # min_child_samples for LightGBM on tiny target sets


# ----------------------------------------------------------------------------- params / models
def load_params(path=PARAMS_CSV):
    df = pd.read_csv(path)
    out = {}
    for _, r in df.iterrows():
        name = {"lightgbm": "lgbm"}.get(r["model"], r["model"])
        if name == "logreg":
            p = {"scaler": r["scaler"] == "StandardScaler", "penalty": None if pd.isna(r["penalty"]) else r["penalty"],
                 "C": 1.0 if pd.isna(r["C"]) else float(r["C"])}
        elif name == "lgbm":
            p = {"boosting_type": r["boosting_type"], "learning_rate": float(r["learning_rate"]),
                 "n_estimators": int(r["n_estimators"])}
        else:
            p = {"scaler": r["scaler"] == "StandardScaler", "hidden_layer_sizes": tuple(eval(r["hidden_layer_sizes"])),
                 "activation": r["activation"], "alpha": float(r["alpha"])}
        out.setdefault(r["pair"], {})[name] = p
    return out


def make_model(name, p, small=False, seed=SEED):
    if name == "lgbm":
        return lgb.LGBMClassifier(class_weight="balanced", random_state=seed, verbose=-1, n_jobs=4,
                                  deterministic=True, force_row_wise=True,
                                  min_child_samples=SMALL_LEAF if small else 20, **p)
    if name == "logreg":
        lr = LogisticRegression(solver="saga", max_iter=500, class_weight="balanced", random_state=seed,
                                C=p["C"], penalty=p["penalty"])
        return Pipeline([("scaler", StandardScaler() if p["scaler"] else "passthrough"), ("model", lr)])
    mlp = MLPClassifier(solver="adam", max_iter=500, random_state=seed, hidden_layer_sizes=p["hidden_layer_sizes"],
                        activation=p["activation"], alpha=p["alpha"])
    return Pipeline([("scaler", StandardScaler() if p["scaler"] else "passthrough"), ("model", mlp)])


def proba(m, X):
    return m.predict_proba(X)[:, 1]


def finetune(name, base, p, X_src, y_src, X_k, y_k, seed=SEED):
    """Update a fitted source model with k labelled target spectra."""
    if name == "lgbm":   # extra trees on top of the source booster
        cfg = dict(p, n_estimators=25, learning_rate=p["learning_rate"] * 0.3)
        m = make_model("lgbm", cfg, small=True, seed=seed)
        return m.fit(X_k, y_k, init_model=base.booster_)
    if name == "logreg":  # refit on source + up-weighted target (target block weighs as much as the source)
        m = make_model("logreg", p, seed=seed)
        w = np.r_[np.ones(len(y_src)), np.full(len(y_k), len(y_src) / len(y_k))]
        return m.fit(np.vstack([X_src, X_k]), np.r_[y_src, y_k], model__sample_weight=w)
    m = copy.deepcopy(base)  # MLP: continue training the source network on the target spectra
    Xs = m.named_steps["scaler"].transform(X_k) if m.named_steps["scaler"] != "passthrough" else X_k
    for _ in range(50):
        m.named_steps["model"].partial_fit(Xs, y_k)
    return m


# ----------------------------------------------------------------------------- data
def load_shift(pair, shift, drop_locked_test=False):
    """Return X_src, y_src, X_tgt, y_tgt, site_tgt."""
    z = np.load(A_DIR / f"{pair}.npz", allow_pickle=True)
    X, y, year, fold = z["X"].astype(np.float32), z["y"].astype(int), z["year"].astype(str), z["fold"].astype(str)
    keep = (fold != "test") if drop_locked_test else np.ones(len(y), bool)
    early, late = np.isin(year, ["2015", "2016", "2017"]), year == "2018"
    if shift == "temporal":
        return X[early & keep], y[early & keep], X[late], y[late], np.full(late.sum(), "DRIAMS-A-2018")
    xs = np.load(XSITE_DIR / f"{pair}_cross_site.npz", allow_pickle=True)
    Xt, yt, st = xs["X_test"].astype(np.float32), xs["y_test"].astype(int), xs["site_test"].astype(str)
    src = (late if shift == "cross_site" else early) & keep
    return X[src], y[src], Xt, yt, st


def adapt_eval_split(y, site, frac=0.2, seed=SEED):
    key = np.char.add(site.astype(str), y.astype(str))
    if np.unique(key, return_counts=True)[1].min() < 2:
        key = y
    a, e = next(StratifiedShuffleSplit(1, test_size=1 - frac, random_state=seed).split(np.zeros(len(y)), key))
    return a, e


def sample_k(y_pool, k, seed=SEED):
    if k is None:
        return np.arange(len(y_pool))
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y_pool == 1), np.flatnonzero(y_pool == 0)
    n_pos = min(len(pos), max(2, int(round(k * y_pool.mean()))))
    return np.r_[rng.choice(pos, n_pos, replace=False), rng.choice(neg, min(len(neg), k - n_pos), replace=False)]


def zscore_per_site(X_src, X_pool, s_pool, X_eval, s_eval):
    """Standardise source with its own stats and each target site with stats from its adaptation pool."""
    Xs = StandardScaler().fit_transform(X_src)
    Xp, Xe = np.empty_like(X_pool), np.empty_like(X_eval)
    for s in np.unique(s_eval):
        sc = StandardScaler().fit(X_pool[s_pool == s])
        Xp[s_pool == s], Xe[s_eval == s] = sc.transform(X_pool[s_pool == s]), sc.transform(X_eval[s_eval == s])
    return Xs.astype(np.float32), Xp.astype(np.float32), Xe.astype(np.float32)


# ----------------------------------------------------------------------------- metrics
def score(y, p, site, n_boot):
    rows = []
    groups = [("pooled", np.ones(len(y), bool))] + ([(s, site == s) for s in np.unique(site)] if len(np.unique(site)) > 1 else [])
    for g, m in groups:
        if len(np.unique(y[m])) < 2:
            continue
        r = {"site": g, "n": int(m.sum()), "n_pos": int(y[m].sum()), "prevalence": float(y[m].mean()),
             "auroc": roc_auc_score(y[m], p[m]), "auprc": average_precision_score(y[m], p[m])}
        if n_boot:
            _, r["auroc_lo"], r["auroc_hi"] = bootstrap_ci(y[m], p[m], roc_auc_score, n_boot=n_boot, seed=SEED)
            _, r["auprc_lo"], r["auprc_hi"] = bootstrap_ci(y[m], p[m], average_precision_score, n_boot=n_boot, seed=SEED)
        rows.append(r)
    return rows


# ----------------------------------------------------------------------------- main loop
def run(shifts, pairs, models, budgets, n_boot, drop_locked_test, out):
    params = load_params()
    out.mkdir(parents=True, exist_ok=True)
    (out / "preds").mkdir(exist_ok=True)
    (out / "long").mkdir(exist_ok=True)
    rows = []
    for shift in shifts:
        for pair in pairs:
            X_src, y_src, X_t, y_t, s_t = load_shift(pair, shift, drop_locked_test)
            a, e = adapt_eval_split(y_t, s_t)
            X_pool, y_pool, s_pool, X_ev, y_ev, s_ev = X_t[a], y_t[a], s_t[a], X_t[e], y_t[e], s_t[e]
            Xs_z, Xp_z, Xe_z = zscore_per_site(X_src, X_pool, s_pool, X_ev, s_ev)
            print(f"\n== {shift} | {pair}: source {len(y_src)} ({y_src.mean():.1%} R), target {len(y_t)} "
                  f"({y_t.mean():.1%} R), adapt pool {len(y_pool)}, eval {len(y_ev)}", flush=True)
            for name in models:
                p = params[pair][name]
                t0 = time.time()
                base = make_model(name, p).fit(X_src, y_src)
                preds = {"0_zero_shot|all": proba(base, X_t)}
                tag = dict(shift=shift, pair=pair, model=name)
                for r in score(y_t, preds["0_zero_shot|all"], s_t, n_boot):          # shift table: full target set
                    rows.append({**tag, "method": "0_zero_shot", "budget": "-", "eval_set": "full_target", **r})
                ev = {"0_zero_shot|-": proba(base, X_ev)}
                ev["1_zscore|-"] = proba(make_model(name, p).fit(Xs_z, y_src), Xe_z)
                for k in budgets:
                    idx = sample_k(y_pool, k)
                    b = f"k={len(idx)}" if k else f"20pct(n={len(idx)})"
                    ev[f"2_finetune|{b}"] = proba(finetune(name, base, p, X_src, y_src, X_pool[idx], y_pool[idx]), X_ev)
                    ev[f"3_target_only|{b}"] = proba(make_model(name, p, small=True).fit(X_pool[idx], y_pool[idx]), X_ev)
                for key, pr in ev.items():                                             # recovery table: 80% eval part
                    method, b = key.split("|")
                    for r in score(y_ev, pr, s_ev, n_boot):
                        rows.append({**tag, "method": method, "budget": b, "eval_set": "eval80", **r})
                np.savez_compressed(out / "preds" / f"{shift}_{pair}_{name}.npz", y_full=y_t, site_full=s_t,
                                    p_full=preds["0_zero_shot|all"], eval_idx=e, y_eval=y_ev, site_eval=s_ev,
                                    **{k.replace("|", "__").replace("=", "").replace("(", "_").replace(")", ""): v for k, v in ev.items()})
                z = [r for r in rows if r["shift"] == shift and r["pair"] == pair and r["model"] == name
                     and r["eval_set"] == "full_target" and r["site"] == "pooled"][0]
                print(f"   {name:6s} zero-shot AUROC {z['auroc']:.3f} [{z.get('auroc_lo', np.nan):.3f}, "
                      f"{z.get('auroc_hi', np.nan):.3f}]  ({time.time() - t0:.0f}s)", flush=True)
                unit = [r for r in rows if r["shift"] == shift and r["pair"] == pair and r["model"] == name]
                pd.DataFrame(unit).to_csv(out / "long" / f"{shift}_{pair}_{name}.csv", index=False)
    return pd.DataFrame(rows)


def ci(m, lo, hi):
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def build_tables(out):
    """Merge every saved unit and write the three RQ (c) tables from the same numbers."""
    d = pd.concat([pd.read_csv(f) for f in sorted((out / "long").glob("*.csv"))], ignore_index=True)
    d.to_csv(out / "rqc_long.csv", index=False)
    full = d[d.eval_set == "full_target"].copy()
    full["AUROC [95% CI]"] = [ci(*v) for v in full[["auroc", "auroc_lo", "auroc_hi"]].values]
    full["AUPRC [95% CI]"] = [ci(*v) for v in full[["auprc", "auprc_lo", "auprc_hi"]].values]
    cv = pd.read_csv(ROOT / "results/weis2022_v2/DRIAMS-A/cv_results.csv", header=[0, 1], index_col=[0, 1])
    pooled = full[full.site == "pooled"]
    shift_tab = pooled.pivot_table(index=["pair", "model"], columns="shift", values="AUROC [95% CI]", aggfunc="first")
    cvm = {(p, {"lightgbm": "lgbm"}.get(m, m)): f"{cv.loc[(p, m), ('auroc', 'mean')]:.3f} ± {cv.loc[(p, m), ('auroc', 'std')]:.3f}"
           for p, m in cv.index if m != "prior"}
    shift_tab.insert(0, "DRIAMS-A CV (mean ± sd)", [cvm.get(i, "") for i in shift_tab.index])
    shift_tab.to_csv(out / "table_shift_auroc.csv")
    auprc_tab = pooled.pivot_table(index=["pair", "model"], columns="shift", values="AUPRC [95% CI]", aggfunc="first")
    prev = pooled.pivot_table(index=["pair", "model"], columns="shift", values="prevalence", aggfunc="first")
    for c in prev.columns:
        auprc_tab[f"{c} no-skill AUPRC"] = prev[c].round(3)
    auprc_tab.to_csv(out / "table_shift_auprc.csv")
    site_tab = full[full.site != "pooled"].pivot_table(index=["pair", "model", "shift"], columns="site",
                                                      values="AUROC [95% CI]", aggfunc="first")
    site_n = full[full.site != "pooled"].pivot_table(index=["pair", "model", "shift"], columns="site",
                                                    values="n_pos", aggfunc="first")
    site_tab.join(site_n.add_suffix(" n_resistant")).to_csv(out / "table_per_hospital_auroc.csv")
    rec = d[(d.eval_set == "eval80") & (d.site == "pooled")].copy()
    rec["AUROC [95% CI]"] = [ci(*v) for v in rec[["auroc", "auroc_lo", "auroc_hi"]].values]
    rec.pivot_table(index=["shift", "pair", "method", "budget"], columns="model", values="AUROC [95% CI]",
                    aggfunc="first").to_csv(out / "table_recovery_auroc.csv")
    print(f"tables written to {out} from {len(d)} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shifts", nargs="+", default=["temporal", "cross_site", "combined"])
    ap.add_argument("--pairs", nargs="+", default=PAIRS)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--drop-locked-test", action="store_true",
                    help="exclude the locked DRIAMS-A test spectra from every training set")
    ap.add_argument("--out", default=str(ROOT / "results/rqC"))
    ap.add_argument("--tables-only", action="store_true", help="only rebuild the tables from saved units")
    a = ap.parse_args()
    out = Path(a.out)
    if a.tables_only:
        return build_tables(out)
    cfg = {**vars(a), "seed": SEED, "budgets": [25, 50, "20pct"], "lgbm_small_min_child_samples": SMALL_LEAF,
           "params_file": str(PARAMS_CSV.relative_to(ROOT))}
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    run(a.shifts, a.pairs, a.models, (25, 50, None), a.n_boot, a.drop_locked_test, out)
    build_tables(out)


if __name__ == "__main__":
    main()
