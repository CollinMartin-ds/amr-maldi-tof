"""RQ (d): uncertainty-aware prediction. Ensembles, conformal prediction and selective prediction.

Question: if the model may abstain on uncertain isolates, how many can be flagged early at a fixed error
rate (5%), and does the uncertainty still work at later years and at other hospitals (RQ c shifts)?

Models (tuned Weis et al. 2022 hyperparameters from results/weis2022_v2, via amr.rqc.make_model):
  lgbm : bootstrap ensemble, K = 10. Each member is trained on a resample of whole cases (case_no drawn with
         replacement) with subsample=0.8 / colsample_bytree=0.5 and its own seed, so the members disagree.
  mlp  : deep ensemble, K = 5. Same data, different seeds.
  single : the plain tuned model (seed 0), trained on the same data: the reference to beat.

Calibration and conformal (one held-out calibration split, 20% of the training cases, never used to fit models):
  Platt map f fitted on the ensemble's mean raw probability. f is applied to every member, and the ensemble
  probability is the mean of the calibrated members (class_weight="balanced" distorts raw probabilities).
  Uncertainty decomposition on the calibrated members:
    total = H(mean_k p_k)   aleatoric = mean_k H(p_k)   epistemic = total - aleatoric   (H = binary entropy)
  Label-conditional (Mondrian) split conformal, alpha = 0.05, nonconformity 1 - p(y): prediction sets
  {S}, {R}, {S,R} or {} with >= 95% coverage within each class, if the new data are exchangeable with the
  calibration split. Platt and conformal share the calibration split (2-parameter Platt; minor caveat).

Settings:
  within_A   : DRIAMS-A dev set, the 5 v2 outer folds (amr.rqb.outer_folds). Locked test set untouched.
  temporal / cross_site / combined : the RQ (c) shifts (amr.rqc.load_shift); evaluated on the full target set.

Selective prediction: isolates are ranked by a confidence score and the least confident are abstained on.
Scores: single_conf (|p - 0.5| of the single model), ens_total, ens_epistemic, conformal_conf
(1 - smaller conformal p-value; abstaining on the lowest values = sweeping alpha. A fixed alpha = 0.05 cannot reach
5% error among singletons by construction, since the wrong singletons are exactly the misses.)
Reported: coverage at 5% error, AURC, error-detection AUROC, and at the 5%-error cut: missed resistant among
retained isolates, and the share of all resistant isolates flagged early.

Usage (repo root):
  PYTHONPATH=src python -m amr.uncertainty --smoke                                  # synthetic data, ~1 min
  PYTHONPATH=src python -m amr.uncertainty --settings within_A --pairs S_aureus_oxacillin
  PYTHONPATH=src python -m amr.uncertainty                                          # everything, resumable
  PYTHONPATH=src python -m amr.uncertainty --tables-only
Data version from AMR_VERSION (default v3, see amr.config); v3 needs `python -m amr.make_v3` and `python -m amr.tune` first.
Output: results/v3/uncertainty/ (v2: results/uncertainty/) with long/, preds/, table_*.csv, fig_*.png, config.json
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from amr.calibration import apply_platt, fit_platt
from amr.config import PARAMS_CSV, VERSION, results_dir  # AMR_VERSION, default v3
from amr.metrics import evaluate, expected_calibration_error
from amr.rqc import PAIRS, ROOT, SEED, load_params, load_shift, make_model, proba

SETTINGS = ["within_A", "temporal", "cross_site", "combined"]
MODELS = ["lgbm", "mlp"]
LGBM_DIVERSITY = dict(subsample=0.8, subsample_freq=1, colsample_bytree=0.5)
SCORES = ["single_conf", "ens_total", "ens_epistemic", "conformal_conf"]


# ----------------------------------------------------------------------------- uncertainty
def binary_entropy(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def decompose(P):
    """P: (K members, n) probabilities of resistance. Returns p_mean, total, aleatoric, epistemic."""
    P = np.atleast_2d(np.asarray(P, float))
    p_mean = P.mean(0)
    total = binary_entropy(p_mean)
    aleatoric = binary_entropy(P).mean(0)
    return p_mean, total, aleatoric, np.maximum(total - aleatoric, 0.0)   # >= 0 by Jensen; clip float noise


# ----------------------------------------------------------------------------- splits and ensembles
def case_bootstrap(groups, rng):
    """Indices of a bootstrap resample of whole cases: draw cases with replacement, keep all their spectra."""
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    return np.concatenate([members[d] for d in rng.integers(0, len(uniq), len(uniq))])


def fit_cal_split(y, groups, frac=0.2, seed=SEED):
    """Fit / calibration split of a training set, whole cases on one side, stratified by label."""
    fit, cal = next(StratifiedGroupKFold(round(1 / frac), shuffle=True, random_state=seed)
                    .split(np.zeros(len(y)), y, groups))
    assert not set(np.asarray(groups)[fit]) & set(np.asarray(groups)[cal])
    return fit, cal


def make_member(name, p, seed):
    m = make_model(name, p, seed=seed)
    if name == "lgbm":
        m.set_params(**LGBM_DIVERSITY)
    return m


def fit_ensemble(name, p, X, y, groups, K, seed=SEED):
    rng = np.random.default_rng(seed)
    members = []
    for k in range(K):
        idx = np.arange(len(y))
        if name == "lgbm":   # bootstrap of cases; redraw in the (rare) case that one class is missing
            for _ in range(100):
                idx = case_bootstrap(groups, rng)
                if len(np.unique(y[idx])) == 2:
                    break
        members.append(make_member(name, p, seed + 1 + k).fit(X[idx], y[idx]))
    return members


def predict_members(members, X):
    return np.stack([proba(m, X) for m in members])


# ----------------------------------------------------------------------------- conformal
def conformal_thresholds(y, p, alpha=0.05):
    """Label-conditional split conformal. Nonconformity of class c: 1 - P(c). Returns {c: threshold}."""
    q = {}
    for c in (0, 1):
        s = np.sort(p[y == 0] if c == 0 else 1 - p[y == 1])
        n = len(s)
        r = int(np.ceil((n + 1) * (1 - alpha)))
        q[c] = np.inf if r > n else float(s[r - 1])
    return q


def conformal_sets(p, q):
    """Boolean membership of S and R in each prediction set."""
    return p <= q[0], (1 - p) <= q[1]


def conformal_pvalues(y_cal, p_cal, p):
    """Label-conditional conformal p-values of S and R for each new probability p.
    The set at level alpha is {c : pval_c > alpha}; it is a singleton iff the smaller p-value is <= alpha, so
    ranking by 1 - min(pval) sweeps alpha (used as the conformal confidence score)."""
    out = []
    for c, s_new in ((0, p), (1, 1 - p)):
        s_cal = np.sort(p_cal[y_cal == 0] if c == 0 else 1 - p_cal[y_cal == 1])
        n_ge = len(s_cal) - np.searchsorted(s_cal, s_new, side="left")
        out.append((n_ge + 1) / (len(s_cal) + 1))
    return out[0], out[1]


# ----------------------------------------------------------------------------- selective prediction
def risk_coverage(correct, conf):
    """Risk-coverage curve, cut only between distinct confidence values (ties are kept or dropped together).
    Returns coverage, risk at each cut and the per-spectrum risk (for AURC)."""
    correct, conf = np.asarray(correct, float), np.asarray(conf, float)
    order = np.argsort(-conf, kind="stable")
    c = conf[order]
    kept = np.arange(1, len(c) + 1)
    risk = np.cumsum(1 - correct[order]) / kept
    cut = np.r_[c[1:] != c[:-1], True]
    # every spectrum gets the risk at the end of its tie group
    ends = np.flatnonzero(cut)
    full = risk[ends][np.searchsorted(ends, np.arange(len(c)))]
    return kept[cut] / len(c), risk[cut], full


def coverage_at_error(correct, conf, max_err=0.05):
    cov, risk, _ = risk_coverage(correct, conf)
    ok = risk <= max_err
    return float(cov[ok].max()) if ok.any() else 0.0


def aurc(correct, conf):
    return float(risk_coverage(correct, conf)[2].mean())


def selective_summary(y, pred, conf, max_err=0.05):
    correct = (pred == y).astype(float)
    cov = coverage_at_error(correct, conf, max_err)
    keep = np.zeros(len(y), bool)
    keep[np.argsort(-conf, kind="stable")[:int(round(cov * len(y)))]] = True
    R = y == 1
    wrong = 1 - correct
    return {
        "coverage_at_err": cov,
        "aurc": aurc(correct, conf),
        "error_detect_auroc": roc_auc_score(wrong, -conf) if 0 < wrong.sum() < len(wrong) else np.nan,
        "missed_R_among_retained": float((pred[keep & R] == 0).mean()) if (keep & R).any() else np.nan,
        "R_flagged_early": float((keep & R & (pred == 1)).sum() / R.sum()) if R.any() else np.nan,
    }


def confidences(pr, thr=0.5):
    """Confidence score and the prediction it goes with, for each selective-prediction score."""
    pred_e = (pr["p_cal"] >= thr).astype(int)
    single = (pr["p_single_cal"] >= thr).astype(int)
    return {
        "single_conf": (np.abs(pr["p_single_cal"] - thr), single),
        "ens_total": (-pr["total"], pred_e),
        "ens_epistemic": (-pr["epistemic"], pred_e),
        "conformal_conf": (1 - np.minimum(pr["pval_S"], pr["pval_R"]), (pr["pval_R"] > pr["pval_S"]).astype(int)),
    }


def boot_ci(fn, arrays, n_boot, seed=SEED, alpha=0.05):
    """Percentile bootstrap CI of fn(*arrays) over spectra (B/C/D have no case IDs)."""
    if not n_boot:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    n, stats = len(arrays[0]), []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        v = fn(*(a[i] for a in arrays))
        if np.isfinite(v):
            stats.append(v)
    if not stats:
        return np.nan, np.nan
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


# ----------------------------------------------------------------------------- one evaluation unit
def unit_rows(pr, n_boot, thr=0.5, max_err=0.05):
    """Long-format metric rows for one setting x pair x model: pooled and per site."""
    y, site = pr["y"], pr["site"]
    conf = confidences(pr, thr)
    in_true = np.where(y == 1, pr["in_R"], pr["in_S"])
    sites = [("pooled", np.ones(len(y), bool))] + \
        ([(s, site == s) for s in np.unique(site)] if len(np.unique(site)) > 1 else [])
    rows = []
    for g, m in sites:
        yy = y[m]
        base = {"site": g, "n": int(m.sum()), "n_pos": int(yy.sum())}

        def add(family, score, metric, value, lo=np.nan, hi=np.nan):
            rows.append({**base, "family": family, "score": score, "metric": metric,
                         "value": float(value), "lo": lo, "hi": hi})

        two = len(np.unique(yy)) == 2
        for score, cal, raw in (("single", "p_single_cal", "p_single_raw"), ("ensemble", "p_cal", "p_ens_raw")):
            if two:
                for k, v in evaluate(yy, pr[cal][m]).items():
                    add("discrimination", score, k, v)
            add("discrimination", score, "ece_raw", expected_calibration_error(yy, pr[raw][m]))

        for score in SCORES:
            c, pred = conf[score][0][m], conf[score][1][m]
            s = selective_summary(yy, pred, c, max_err)
            lo, hi = boot_ci(lambda a, b: coverage_at_error(a, b, max_err), ((pred == yy).astype(float), c), n_boot)
            add("selective", score, "coverage_at_err", s.pop("coverage_at_err"), lo, hi)
            for k, v in s.items():
                add("selective", score, k, v)

        it, iS, iR = in_true[m], pr["in_S"][m], pr["in_R"][m]
        add("conformal", "conformal", "coverage", it.mean(), *boot_ci(np.mean, (it.astype(float),), n_boot))
        if (yy == 1).any():
            add("conformal", "conformal", "coverage_R", it[yy == 1].mean(),
                *boot_ci(np.mean, (it[yy == 1].astype(float),), n_boot))
        if (yy == 0).any():
            add("conformal", "conformal", "coverage_S", it[yy == 0].mean())
        add("conformal", "conformal", "singleton_rate", (iS ^ iR).mean())
        add("conformal", "conformal", "both_rate", (iS & iR).mean())
        add("conformal", "conformal", "empty_rate", (~iS & ~iR).mean())

        for k in ("total", "aleatoric", "epistemic"):
            add("uncertainty", "ensemble", f"mean_{k}", pr[k][m].mean())
        if len(pr["epi_ref"]):   # shift settings: can epistemic uncertainty tell target spectra from in-domain ones?
            lab = np.r_[np.zeros(len(pr["epi_ref"])), np.ones(m.sum())]
            add("uncertainty", "ensemble", "ood_auroc_epistemic", roc_auc_score(lab, np.r_[pr["epi_ref"], pr["epistemic"][m]]))
            add("uncertainty", "ensemble", "mean_epistemic_in_domain", pr["epi_ref"].mean())
    return rows


def fit_and_predict(name, p, u, K, alpha):
    """Fit ensemble + single model on u's fit part, calibrate on its calibration part, predict its eval part."""
    members = fit_ensemble(name, p, u.X_fit, u.y_fit, u.g_fit, K)
    single = make_model(name, p).fit(u.X_fit, u.y_fit)
    P_ev, P_cal = predict_members(members, u.X_ev), predict_members(members, u.X_cal)
    f = fit_platt(u.y_cal, P_cal.mean(0))
    Pc_ev = np.stack([apply_platt(f, row) for row in P_ev])
    Pc_cal = np.stack([apply_platt(f, row) for row in P_cal])
    p_cal, total, ale, epi = decompose(Pc_ev)
    p_cal_cal, _, _, epi_cal = decompose(Pc_cal)
    q = conformal_thresholds(u.y_cal, p_cal_cal, alpha)
    in_S, in_R = conformal_sets(p_cal, q)
    pval_S, pval_R = conformal_pvalues(u.y_cal, p_cal_cal, p_cal)
    ps_ev, ps_cal = proba(single, u.X_ev), proba(single, u.X_cal)
    return dict(y=u.y_ev, site=u.s_ev, fold=np.full(len(u.y_ev), u.fold), P=Pc_ev,
                p_ens_raw=P_ev.mean(0), p_cal=p_cal, total=total, aleatoric=ale, epistemic=epi,
                p_single_raw=ps_ev, p_single_cal=apply_platt(fit_platt(u.y_cal, ps_cal), ps_ev),
                in_S=in_S, in_R=in_R, pval_S=pval_S, pval_R=pval_R, epi_ref=epi_cal, q_S=np.full(len(u.y_ev), q[0]), q_R=np.full(len(u.y_ev), q[1]))


# ----------------------------------------------------------------------------- data
def synthetic_data(seed=SEED):
    """Smoke-test data: 2000 source spectra in cases of 3, and 1000 target spectra at two shifted 'sites'."""
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=3000, n_features=40, n_informative=8, n_redundant=4, weights=[0.8],
                               flip_y=0.02, shuffle=False, random_state=seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    X, y = X[perm].astype(np.float32), y[perm].astype(int)
    g = np.array([f"case{i // 3}" for i in range(2000)])
    Xt, yt = X[2000:].copy(), y[2000:]
    st = np.where(np.arange(1000) < 500, "SITE-B", "SITE-C")
    Xt[st == "SITE-B", :8] += 1.5      # strong shift on the informative features
    Xt[st == "SITE-B"] += rng.normal(0, 0.5, Xt[st == "SITE-B"].shape).astype(np.float32)
    Xt[st == "SITE-C", :8] += 0.3      # mild shift
    return (X[:2000], y[:2000], g), (Xt, yt, st)


def smoke_params():
    return {"synthetic": {"lgbm": {"boosting_type": "gbdt", "learning_rate": 0.1, "n_estimators": 50},
                          "mlp": {"scaler": True, "hidden_layer_sizes": (32,), "activation": "relu", "alpha": 1e-3}}}


def load_units(setting, pair, smoke=False, drop_locked_test=False):
    """Evaluation units: one per outer fold (within_A) or one per shift. Each has fit / cal / eval parts."""
    from amr.rqb import check_no_case_overlap, load_dev, outer_folds
    units = []
    if setting == "within_A":
        X, y, g = synthetic_data()[0] if smoke else load_dev(pair)
        folds = outer_folds(y, g)
        check_no_case_overlap(pair, g, folds)
        for k, (tr, va) in enumerate(folds):
            f, c = fit_cal_split(y[tr], g[tr])
            f, c = tr[f], tr[c]
            units.append(SimpleNamespace(X_fit=X[f], y_fit=y[f], g_fit=g[f], X_cal=X[c], y_cal=y[c],
                                         X_ev=X[va], y_ev=y[va], s_ev=np.full(len(va), "DRIAMS-A"), fold=k))
        return units
    if smoke:
        (Xs, ys, gs), (Xt, yt, st) = synthetic_data()
    else:
        Xs, ys, Xt, yt, st, _, gs = load_shift(pair, setting, drop_locked_test, src_groups=True)
    f, c = fit_cal_split(ys, gs)
    return [SimpleNamespace(X_fit=Xs[f], y_fit=ys[f], g_fit=gs[f], X_cal=Xs[c], y_cal=ys[c],
                            X_ev=Xt, y_ev=yt, s_ev=st.astype(str), fold=-1)]


# ----------------------------------------------------------------------------- main loop
def run(a):
    out = Path(a.out)
    (out / "long").mkdir(parents=True, exist_ok=True)
    (out / "preds").mkdir(exist_ok=True)
    params_csv = Path(a.params)
    if not a.smoke and not params_csv.exists():
        raise SystemExit(f"{params_csv} not found: tune the {VERSION} baselines first "
                         f"(PYTHONPATH=src python -m amr.tune), pass --params, or set AMR_VERSION.")
    params = smoke_params() if a.smoke else load_params(params_csv)
    K = {"lgbm": a.k_lgbm, "mlp": a.k_mlp}
    for setting in a.settings:
        label = setting + ("_nolocked" if a.drop_locked_test and setting != "within_A" else "")
        for pair in a.pairs:
            todo = [m for m in a.models if a.redo or not (out / "long" / f"{label}_{pair}_{m}.csv").exists()]
            if not todo:
                print(f"{label} | {pair}: done, skipped", flush=True)
                continue
            units = load_units(setting, pair, a.smoke, a.drop_locked_test)
            print(f"\n== {label} | {pair}: {len(units)} unit(s), eval n = {sum(len(u.y_ev) for u in units)}", flush=True)
            for name in todo:
                t0 = time.time()
                parts = [fit_and_predict(name, params[pair][name], u, K[name], a.alpha) for u in units]
                pr = {k: np.concatenate([d[k] for d in parts], axis=1 if k == "P" else 0) for k in parts[0]}
                if setting == "within_A":
                    pr["epi_ref"] = np.array([])
                np.savez_compressed(out / "preds" / f"{label}_{pair}_{name}.npz", **pr)
                rows = pd.DataFrame(unit_rows(pr, a.n_boot, a.threshold, a.max_err))
                rows.insert(0, "model", name)
                rows.insert(0, "pair", pair)
                rows.insert(0, "setting", label)
                rows.to_csv(out / "long" / f"{label}_{pair}_{name}.csv", index=False)
                pooled = rows[(rows.site == "pooled") & (rows.metric == "coverage_at_err")].set_index("score").value
                auc = rows[(rows.site == "pooled") & (rows.metric == "auroc")].set_index("score").value
                cov = rows[(rows.site == "pooled") & (rows.metric == "coverage")].value.iloc[0]
                print(f"   {name:5s} AUROC single {auc.get('single', np.nan):.3f} / ens {auc.get('ensemble', np.nan):.3f} | "
                      f"coverage@{a.max_err:.0%}err: " + ", ".join(f"{s} {pooled[s]:.2f}" for s in SCORES) +
                      f" | conformal coverage {cov:.3f}  ({time.time() - t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------- tables and figures
def fmt_ci(v, lo, hi):
    return f"{v:.3f}" if not np.isfinite(lo) else f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def build_tables(out, max_err=0.05):
    files = sorted((out / "long").glob("*.csv"))
    if not files:
        print("no results yet")
        return
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d.to_csv(out / "uncertainty_long.csv", index=False)
    d["cell"] = [fmt_ci(v, lo, hi) for v, lo, hi in zip(d.value, d.lo, d.hi)]
    idx = ["setting", "pair", "model", "site", "n", "n_pos"]
    sel = d[d.family == "selective"].pivot_table(index=idx + ["score"], columns="metric", values="cell", aggfunc="first")
    sel.to_csv(out / "table_selective.csv")
    head = d[(d.family == "selective") & (d.metric == "coverage_at_err")].pivot_table(
        index=idx, columns="score", values="cell", aggfunc="first")[SCORES]
    head.to_csv(out / "table_coverage_at_err.csv")
    d[d.family == "conformal"].pivot_table(index=idx, columns="metric", values="cell", aggfunc="first") \
        .to_csv(out / "table_conformal.csv")
    d[d.family == "uncertainty"].pivot_table(index=idx, columns="metric", values="value", aggfunc="first") \
        .round(4).to_csv(out / "table_shift_uncertainty.csv")
    d[(d.family == "discrimination") & d.metric.isin(["auroc", "auprc", "brier", "ece", "ece_raw"])].pivot_table(
        index=idx + ["score"], columns="metric", values="value", aggfunc="first").round(4) \
        .to_csv(out / "table_discrimination.csv")
    print(f"\nCoverage at {max_err:.0%} error (pooled)\n",
          head.reset_index().query("site == 'pooled'").drop(columns=["site"]).to_string(index=False))
    plot_all(out, d, max_err)


def plot_all(out, d, max_err):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    preds = {f.stem: f for f in (out / "preds").glob("*.npz")}
    settings = [s for s in d.setting.unique()]
    pairs = list(d.pair.unique())
    shift_settings = [s for s in settings if not s.startswith("within_A")]
    colors = dict(zip(SCORES, ["#7f7f7f", "#1f77b4", "#d62728", "#2ca02c"]))
    for name in d.model.unique():
        # risk-coverage curves: rows = pairs, columns = settings
        fig, axes = plt.subplots(len(pairs), len(settings), figsize=(3.2 * len(settings), 2.8 * len(pairs)), squeeze=False)
        for i, pair in enumerate(pairs):
            for j, setting in enumerate(settings):
                ax = axes[i][j]
                f = preds.get(f"{setting}_{pair}_{name}")
                if f is None:
                    ax.axis("off")
                    continue
                pr = dict(np.load(f))
                for score, (c, pred) in confidences(pr).items():
                    cov, risk, _ = risk_coverage((pred == pr["y"]).astype(float), c)
                    ax.plot(cov, risk, lw=1.2, marker="o" if len(cov) < 5 else None, ms=3,
                            color=colors[score], label=score)
                ax.axhline(max_err, ls="--", c="k", lw=0.8)
                ax.set_xlim(0, 1)
                ax.set_ylim(0, max(0.3, ax.get_ylim()[1]))
                ax.set_title(f"{pair.replace('_', ' ')}\n{setting}", fontsize=8)
                if i == len(pairs) - 1:
                    ax.set_xlabel("coverage (share decided)")
                if j == 0:
                    ax.set_ylabel("error on decided")
        axes[0][0].legend(fontsize=6.5, frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"fig_risk_coverage_{name}.png", dpi=200)
        plt.close(fig)

        if not shift_settings:
            continue
        # epistemic uncertainty: in-domain calibration split vs each target site
        fig, axes = plt.subplots(len(pairs), len(shift_settings), figsize=(3.2 * len(shift_settings), 2.6 * len(pairs)),
                                 squeeze=False)
        for i, pair in enumerate(pairs):
            for j, setting in enumerate(shift_settings):
                ax = axes[i][j]
                f = preds.get(f"{setting}_{pair}_{name}")
                if f is None:
                    ax.axis("off")
                    continue
                pr = dict(np.load(f))
                hi = np.quantile(np.r_[pr["epi_ref"], pr["epistemic"]], 0.99) or 1e-6
                bins = np.linspace(0, hi, 30)
                ax.hist(pr["epi_ref"], bins=bins, density=True, histtype="step", lw=1.5, color="k", label="in-domain (A)")
                for s in np.unique(pr["site"]):
                    ax.hist(pr["epistemic"][pr["site"] == s], bins=bins, density=True, histtype="step", lw=1.2, label=s)
                ax.set_title(f"{pair.replace('_', ' ')}\n{setting}", fontsize=8)
                ax.set_xlabel("epistemic uncertainty")
                ax.legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"fig_epistemic_shift_{name}.png", dpi=200)
        plt.close(fig)

    # conformal coverage per site vs the 1 - alpha target
    c = d[(d.family == "conformal") & d.metric.isin(["coverage", "coverage_R"])]
    if len(c):
        fig, axes = plt.subplots(1, len(pairs), figsize=(4.2 * len(pairs), 3.2), squeeze=False)
        for j, pair in enumerate(pairs):
            ax = axes[0][j]
            sub = c[(c.pair == pair) & (c.site != "pooled") | (c.pair == pair) & (c.setting.str.startswith("within_A"))]
            sub = sub[sub.metric == "coverage_R"].sort_values(["setting", "model", "site"])
            labels = [f"{s}\n{st} {m}" for s, st, m in zip(sub.setting, sub.site, sub.model)]
            err = np.c_[sub.value - sub.lo, sub.hi - sub.value].T
            ax.errorbar(np.arange(len(sub)), sub.value, yerr=np.nan_to_num(err), fmt="o", ms=4)
            ax.axhline(0.95, ls="--", c="k", lw=0.8)
            ax.set_xticks(np.arange(len(sub)))
            ax.set_xticklabels(labels, rotation=90, fontsize=5.5)
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{pair.replace('_', ' ')}: conformal coverage of resistant isolates", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "fig_conformal_coverage_R.png", dpi=200)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--settings", nargs="+", default=SETTINGS, choices=SETTINGS)
    ap.add_argument("--pairs", nargs="+", default=PAIRS)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--k-lgbm", type=int, default=10)
    ap.add_argument("--k-mlp", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.05, help="conformal miscoverage per class")
    ap.add_argument("--max-err", type=float, default=0.05, help="error target for selective prediction")
    ap.add_argument("--threshold", type=float, default=0.5, help="decision threshold on calibrated probability")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--drop-locked-test", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="synthetic data, small ensembles, ~1 min")
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--params", default=str(PARAMS_CSV), help="frozen_params.csv of the tuned baselines")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.smoke:
        a.pairs = ["synthetic"]
        a.settings = [s for s in a.settings if s in ("within_A", "cross_site")]
        a.k_lgbm, a.k_mlp, a.n_boot = min(a.k_lgbm, 3), min(a.k_mlp, 3), min(a.n_boot, 200)
    out = Path(a.out or (ROOT / "results/uncertainty_smoke" if a.smoke else results_dir("uncertainty")))
    a.out = str(out)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    if not a.tables_only:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps({**vars(a), "lgbm_diversity": LGBM_DIVERSITY, "version": VERSION,
                                                     "params_file": a.params},
                                                    indent=2, default=str))
        run(a)
    build_tables(out, a.max_err)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
