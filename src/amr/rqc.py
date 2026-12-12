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
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier  # noqa: F401

from amr.mlp import MLP64
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from amr.metrics import bootstrap_ci

PAIRS = ["S_aureus_oxacillin", "E_coli_ceftriaxone", "K_pneumoniae_ceftriaxone"]
MODELS = ["lgbm", "logreg", "mlp"]
SEED = 0
from amr.config import A_DIR, BASELINE_DIR, MLP_MAX_ITER, PARAMS_CSV, ROOT, VERSION, XSITE_DIR, results_dir  # AMR_VERSION, default v3
EXCLUDE_LOCKED = VERSION != "v2"  # v3: the locked test set is reserved for the final evaluation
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
    mlp = MLP64(solver="adam", max_iter=MLP_MAX_ITER, random_state=seed, hidden_layer_sizes=p["hidden_layer_sizes"],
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
def load_shift(pair, shift, drop_locked_test=False, src_groups=False):
    """Return X_src, y_src, X_tgt, y_tgt, site_tgt, groups_tgt (case IDs, or None where they do not exist).

    v3 (default): the locked DRIAMS-A test spectra are left out of everything here, training and target, so they
    stay untouched for the final evaluation (python -m amr.tune --evaluate-test).
    v2 only, drop_locked_test: the locked test spectra are removed from every training set, and the temporal
    test set becomes the locked 2018 test spectra only (the "clean" temporal test of the v2 analysis).
    """
    z = np.load(A_DIR / f"{pair}.npz", allow_pickle=True)
    X, y, year, fold = z["X"].astype(np.float32), z["y"].astype(int), z["year"].astype(str), z["fold"].astype(str)
    group = z["group"].astype(str)
    keep = (fold != "test") if (drop_locked_test or EXCLUDE_LOCKED) else np.ones(len(y), bool)
    early, late = np.isin(year, ["2015", "2016", "2017"]), year == "2018"
    if shift == "temporal":
        tgt = late & (fold == "test") if drop_locked_test else late & keep
        out = (X[early & keep], y[early & keep], X[tgt], y[tgt], np.full(tgt.sum(), "DRIAMS-A-2018"), group[tgt])
        return out + (group[early & keep],) if src_groups else out
    xs = np.load(XSITE_DIR / f"{pair}_cross_site.npz", allow_pickle=True)
    Xt, yt, st = xs["X_test"].astype(np.float32), xs["y_test"].astype(int), xs["site_test"].astype(str)
    src = (late if shift == "cross_site" else early) & keep
    out = (X[src], y[src], Xt, yt, st, None)   # DRIAMS-B/C/D have no case IDs
    return out + (group[src],) if src_groups else out


def adapt_eval_split(y, site, groups=None, frac=0.2, seed=SEED):
    """20% adaptation pool / 80% evaluation part of the target data.
    With case IDs, whole cases go to one side (StratifiedGroupKFold, one fold = 20%); without, per spectrum."""
    key = np.char.add(site.astype(str), y.astype(str))
    if np.unique(key, return_counts=True)[1].min() < 5:
        key = y
    if groups is not None:
        e, a = next(StratifiedGroupKFold(round(1 / frac), shuffle=True, random_state=seed).split(np.zeros(len(y)), key, groups))
        assert not set(groups[a]) & set(groups[e])
        return a, e
    a, e = next(StratifiedShuffleSplit(1, test_size=1 - frac, random_state=seed).split(np.zeros(len(y)), key))
    return a, e


def shift_label(shift, case_split, drop_locked_test):
    """Unit/table label. Old units without a suffix used the per-spectrum adaptation split."""
    return shift + ("_casesplit" if case_split else "") + ("_nolocked" if drop_locked_test else "")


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
def run(shifts, pairs, models, budgets, n_boot, drop_locked_test, out, redo=False, target_split="case"):
    params = load_params()
    out.mkdir(parents=True, exist_ok=True)
    (out / "preds").mkdir(exist_ok=True)
    (out / "long").mkdir(exist_ok=True)
    rows = []
    for shift in shifts:
        for pair in pairs:
            X_src, y_src, X_t, y_t, s_t, g_t = load_shift(pair, shift, drop_locked_test)
            case_split = g_t is not None and target_split == "case"
            label = shift_label(shift, case_split, drop_locked_test)
            a, e = adapt_eval_split(y_t, s_t, g_t if case_split else None)
            X_pool, y_pool, s_pool, X_ev, y_ev, s_ev = X_t[a], y_t[a], s_t[a], X_t[e], y_t[e], s_t[e]
            Xs_z, Xp_z, Xe_z = zscore_per_site(X_src, X_pool, s_pool, X_ev, s_ev)
            print(f"\n== {label} | {pair}: source {len(y_src)} ({y_src.mean():.1%} R), target {len(y_t)} "
                  f"({y_t.mean():.1%} R), adapt pool {len(y_pool)}, eval {len(y_ev)}", flush=True)
            for name in models:
                done = out / "long" / f"{label}_{pair}_{name}.csv"
                if done.exists() and not redo:   # resume: keep finished units
                    rows += pd.read_csv(done).to_dict("records")
                    print(f"   {name:6s} already done, skipped ({done.name})", flush=True)
                    continue
                p = params[pair][name]
                t0 = time.time()
                base = make_model(name, p).fit(X_src, y_src)
                preds = {"0_zero_shot|all": proba(base, X_t)}
                tag = dict(shift=label, pair=pair, model=name)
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
                np.savez_compressed(out / "preds" / f"{label}_{pair}_{name}.npz", y_full=y_t, site_full=s_t,
                                    p_full=preds["0_zero_shot|all"], eval_idx=e, y_eval=y_ev, site_eval=s_ev,
                                    **{k.replace("|", "__").replace("=", "").replace("(", "_").replace(")", ""): v for k, v in ev.items()})
                z = [r for r in rows if r["shift"] == label and r["pair"] == pair and r["model"] == name
                     and r["eval_set"] == "full_target" and r["site"] == "pooled"][0]
                print(f"   {name:6s} zero-shot AUROC {z['auroc']:.3f} [{z.get('auroc_lo', np.nan):.3f}, "
                      f"{z.get('auroc_hi', np.nan):.3f}]  ({time.time() - t0:.0f}s)", flush=True)
                unit = [r for r in rows if r["shift"] == label and r["pair"] == pair and r["model"] == name]
                pd.DataFrame(unit).to_csv(out / "long" / f"{label}_{pair}_{name}.csv", index=False)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- RQ (b) x (c): shared model under shift
def run_shared(shifts, models, n_boot, drop_locked_test, out, redo=False):
    """One model trained on the source data of all 3 pairs (species/drug one-hot appended, tuned exactly as in
    amr.rqb), scored zero-shot on each pair's full target set. Compared with the per-pair models in build_tables."""
    from amr.rqb import PAIRS as RQB_PAIRS, fit_shared, task_features
    (out / "long").mkdir(parents=True, exist_ok=True)
    (out / "preds").mkdir(parents=True, exist_ok=True)
    for shift in shifts:
        label = shift + ("_nolocked" if drop_locked_test else "")
        data = {p: load_shift(p, shift, drop_locked_test, src_groups=True) for p in RQB_PAIRS}
        for name in models:
            done = out / "long" / f"shared_{label}_{name}.csv"
            if done.exists() and not redo:
                print(f"   shared {name:6s} {label}: already done, skipped", flush=True)
                continue
            t0 = time.time()
            Xs = np.vstack([np.hstack([d[0], task_features(p, len(d[1]))]) for p, d in data.items()])
            ys = np.concatenate([d[1] for d in data.values()])
            gs = np.concatenate([np.char.add(f"{p}:", d[6]) for p, d in data.items()])   # case IDs for grouped inner tuning
            model, best, _ = fit_shared(name, Xs, ys, gs)
            rows, preds = [], {}
            for p, (_, _, Xt, yt, st, _, _) in data.items():
                pr = model.predict_proba(np.hstack([Xt, task_features(p, len(yt))]))[:, 1]
                preds[p] = pr
                for r in score(yt, pr, st, n_boot):
                    rows.append({"shift": label, "pair": p, "model": f"shared_{name}", "method": "0_zero_shot",
                                 "budget": "-", "eval_set": "full_target", "chosen": json.dumps(best), **r})
            pd.DataFrame(rows).to_csv(done, index=False)
            np.savez_compressed(out / "preds" / f"shared_{label}_{name}.npz", **{f"p_{p}": v for p, v in preds.items()})
            msg = " | ".join(f"{r['pair'].split('_')[0][:2]} {r['auroc']:.3f}" for r in rows if r["site"] == "pooled")
            print(f"   shared {name:6s} {label}: AUROC {msg}  {best}  ({time.time() - t0:.0f}s)", flush=True)


def paired_delta_ci(y, p_new, p_ref, n_boot=1000, seed=SEED):
    """AUROC(new) - AUROC(ref) on the same spectra, with a paired percentile bootstrap CI."""
    rng = np.random.default_rng(seed)
    d0 = roc_auc_score(y, p_new) - roc_auc_score(y, p_ref)
    ds = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            ds.append(roc_auc_score(y[i], p_new[i]) - roc_auc_score(y[i], p_ref[i]))
    lo, hi = np.quantile(ds, [0.025, 0.975])
    return d0, lo, hi


def shared_vs_perpair_table(out, n_boot=1000):
    rows = []
    for f in sorted((out / "preds").glob("shared_*.npz")):
        label, name = f.stem[len("shared_"):].rsplit("_", 1)
        shift, nolocked = label.replace("_nolocked", ""), label.endswith("_nolocked")
        z = np.load(f)
        for p in PAIRS:
            cands = [c for c in (out / "preds").glob(f"{shift}*_{p}_{name}.npz")
                     if c.name.count("_nolocked") == int(nolocked) and not c.name.startswith("shared_")]
            if not cands or f"p_{p}" not in z.files:
                continue
            ref = np.load(cands[0])
            y = ref["y_full"]
            d, lo, hi = paired_delta_ci(y, z[f"p_{p}"], ref["p_full"], n_boot)
            rows.append({"shift": label, "pair": p, "model": name, "n": len(y),
                         "per-pair AUROC": round(roc_auc_score(y, ref["p_full"]), 3),
                         "shared AUROC": round(roc_auc_score(y, z[f"p_{p}"]), 3),
                         "delta (shared - per-pair) [95% CI]": f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                         "significant": bool(lo > 0 or hi < 0)})
    if rows:
        pd.DataFrame(rows).to_csv(out / "table_shared_vs_perpair.csv", index=False)
        print(pd.DataFrame(rows).to_string(index=False))


def ci(m, lo, hi):
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def build_tables(out):
    """Merge every saved unit and write the three RQ (c) tables from the same numbers."""
    d = pd.concat([pd.read_csv(f) for f in sorted((out / "long").glob("*.csv"))], ignore_index=True)
    d.to_csv(out / "rqc_long_all.csv", index=False)
    d = d[~d.model.astype(str).str.startswith("shared_")]
    d.to_csv(out / "rqc_long.csv", index=False)
    full = d[d.eval_set == "full_target"].copy()
    full["AUROC [95% CI]"] = [ci(*v) for v in full[["auroc", "auroc_lo", "auroc_hi"]].values]
    full["AUPRC [95% CI]"] = [ci(*v) for v in full[["auprc", "auprc_lo", "auprc_hi"]].values]
    cv = pd.read_csv(BASELINE_DIR / "cv_results.csv", header=[0, 1], index_col=[0, 1])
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
    shared_vs_perpair_table(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shifts", nargs="+", default=["temporal", "cross_site", "combined"])
    ap.add_argument("--pairs", nargs="+", default=PAIRS)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--drop-locked-test", action="store_true",
                    help="exclude the locked DRIAMS-A test spectra from every training set")
    ap.add_argument("--out", default=str(results_dir("rqC")))
    ap.add_argument("--tables-only", action="store_true", help="only rebuild the tables from saved units")
    ap.add_argument("--redo", action="store_true", help="recompute units that are already saved")
    ap.add_argument("--target-split", choices=["case", "spectrum"], default="case",
                    help="adaptation/evaluation split of the target data: by case where case IDs exist (DRIAMS-A), "
                         "or per spectrum (to measure how much a per-spectrum split inflates the recovery results)")
    ap.add_argument("--shared", action="store_true", help="also run the shared all-pairs model (RQ b under shift)")
    ap.add_argument("--shared-only", action="store_true", help="only run the shared all-pairs model")
    ap.add_argument("--quick", action="store_true",
                    help="faster run: 200 bootstrap resamples instead of 1000, and adaptation budgets k=50 and 20%% "
                         "only (k=25 dropped; it behaved like k=50). Same models, splits and shifts.")
    a = ap.parse_args()
    budgets = (50, None) if a.quick else (25, 50, None)
    if a.quick and a.n_boot == 1000:
        a.n_boot = 200
    if a.quick:  # the shared model (--shared) also skips its inner tuning
        import amr.rqb
        amr.rqb.QUICK = True
    if a.drop_locked_test and EXCLUDE_LOCKED:
        raise SystemExit("--drop-locked-test is a v2 option. In v3 the locked test set is always left out of RQ (c); "
                         "it is used once, by python -m amr.tune --evaluate-test.")
    out = Path(a.out)
    if a.tables_only:
        return build_tables(out)
    cfg = {**vars(a), "seed": SEED, "budgets": [b if b else "20pct" for b in budgets], "lgbm_small_min_child_samples": SMALL_LEAF,
           "params_file": str(PARAMS_CSV.relative_to(ROOT)), "data_version": VERSION, "data_dir": str(A_DIR.relative_to(ROOT)),
           "locked_test_excluded": EXCLUDE_LOCKED}
    out.mkdir(parents=True, exist_ok=True)
    tag = "_".join(a.shifts) + ("_nolocked" if a.drop_locked_test else "") + ("_shared" if a.shared or a.shared_only else "") \
        + ("" if a.target_split == "case" else "_spectrumsplit")
    (out / f"config_{tag}_{time.strftime('%Y%m%d-%H%M')}.json").write_text(json.dumps(cfg, indent=2))
    if not a.shared_only:
        run(a.shifts, a.pairs, a.models, budgets, a.n_boot, a.drop_locked_test, out, a.redo, a.target_split)
    if a.shared or a.shared_only:
        run_shared(a.shifts, a.models, a.n_boot, a.drop_locked_test, out, a.redo)
    build_tables(out)


if __name__ == "__main__":
    main()
