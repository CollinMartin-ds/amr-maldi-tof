"""Calibration: within DRIAMS-A and under shift (time, hospital). Uses saved predictions only, no retraining.

Within DRIAMS-A  (results/weis2022_v2 out-of-fold predictions, 5 outer folds):
  raw            : the tuned models as they are (class_weight="balanced" distorts probabilities on purpose)
  platt / isotonic: recalibration fitted on the other 4 folds' out-of-fold predictions, applied to the 5th
                    (cross-fitted, so no fold is calibrated on itself)

Under shift  (results/rqC/preds, zero-shot predictions of the source model on the target data):
  raw              : source model as it is
  source_platt     : Platt map learned on DRIAMS-A (v2 out-of-fold predictions) -> does in-hospital calibration carry over?
  target_platt_k   : Platt map fitted on k labelled target spectra from the 20% adaptation pool (k = 25, 50, all),
                     scored on the 80% evaluation part, the same split as the recovery experiments

Metrics: ECE (10 bins), Brier score, mean predicted risk vs observed prevalence (calibration-in-the-large).
Usage (repo root):  PYTHONPATH=src python -m amr.calibration
Output: results/calibration/calibration_within_A.csv, calibration_shift.csv, reliability_*.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from amr.metrics import expected_calibration_error

PAIRS = ["S_aureus_oxacillin", "E_coli_ceftriaxone", "K_pneumoniae_ceftriaxone"]
from amr.config import BASELINE_DIR, ROOT, results_dir  # AMR_VERSION, default v3
V2 = BASELINE_DIR / "folds"  # out-of-fold predictions of the tuned baselines (name kept from v2)
RQC = results_dir("rqC") / "preds"
V2_NAME = {"lgbm": "lightgbm", "logreg": "logreg", "mlp": "mlp"}
SEED = 0


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))[:, None]


def fit_platt(y, p):
    return LogisticRegression(C=1e6, max_iter=1000).fit(logit(p), y)


def apply_platt(m, p):
    return m.predict_proba(logit(p))[:, 1]


def metrics(y, p):
    return {"n": len(y), "n_pos": int(y.sum()), "prevalence": float(y.mean()), "mean_pred": float(p.mean()),
            "ece": expected_calibration_error(y, p), "brier": brier_score_loss(y, p)}


def v2_oof(pair, name):
    folds = [json.loads((V2 / f"{pair}_{V2_NAME[name]}_{k}.json").read_text()) for k in range(5)]
    return [(np.asarray(f["y"], int), np.asarray(f["p"], float)) for f in folds]


def within_A(models):
    rows, curves = [], {}
    for pair in PAIRS:
        for name in models:
            folds = v2_oof(pair, name)
            out = {"raw": [], "platt": [], "isotonic": []}
            for k, (y, p) in enumerate(folds):
                yo = np.concatenate([f[0] for j, f in enumerate(folds) if j != k])
                po = np.concatenate([f[1] for j, f in enumerate(folds) if j != k])
                out["raw"].append((y, p))
                out["platt"].append((y, apply_platt(fit_platt(yo, po), p)))
                out["isotonic"].append((y, IsotonicRegression(out_of_bounds="clip").fit(po, yo).predict(p)))
            for method, lst in out.items():
                per = pd.DataFrame([metrics(y, p) for y, p in lst])
                rows.append({"pair": pair, "model": name, "method": method,
                             "ece_mean": per.ece.mean(), "ece_sd": per.ece.std(),
                             "brier_mean": per.brier.mean(), "brier_sd": per.brier.std(),
                             "mean_pred": per.mean_pred.mean(), "prevalence": per.prevalence.mean()})
                curves[(pair, name, method)] = (np.concatenate([y for y, _ in lst]), np.concatenate([p for _, p in lst]))
    return pd.DataFrame(rows), curves


def pick_pred_file(shift, pair, name):
    """Prefer the case-split version of a shift if it exists (same zero-shot predictions, cleaner adaptation pool)."""
    for label in (f"{shift}_casesplit", shift):
        f = RQC / f"{label}_{pair}_{name}.npz"
        if f.exists():
            return label, f
    return None, None


def under_shift(models, shifts, budgets=(25, 50, None)):
    rows, curves = [], {}
    rng = np.random.default_rng(SEED)
    for shift in shifts:
        for pair in PAIRS:
            for name in models:
                label, f = pick_pred_file(shift, pair, name)
                if f is None:
                    continue
                z = np.load(f, allow_pickle=True)
                y, p, site, e = z["y_full"].astype(int), z["p_full"], z["site_full"].astype(str), z["eval_idx"]
                a = np.setdiff1d(np.arange(len(y)), e)
                ya, pa, ye, pe, se = y[a], p[a], y[e], p[e], site[e]
                yA = np.concatenate([fy for fy, _ in v2_oof(pair, name)])
                pA = np.concatenate([fp for _, fp in v2_oof(pair, name)])
                variants = {"raw": pe, "source_platt": apply_platt(fit_platt(yA, pA), pe)}
                n_calib = {"raw": 0, "source_platt": len(yA)}
                for k in budgets:
                    if k is None:
                        idx = np.arange(len(ya))
                    else:
                        pos, neg = np.flatnonzero(ya == 1), np.flatnonzero(ya == 0)
                        npos = min(len(pos), max(2, int(round(k * ya.mean()))))
                        idx = np.r_[rng.choice(pos, npos, replace=False), rng.choice(neg, min(len(neg), k - npos), replace=False)]
                    if len(np.unique(ya[idx])) < 2:
                        continue
                    key = f"target_platt_k={k}" if k else "target_platt_all"
                    variants[key] = apply_platt(fit_platt(ya[idx], pa[idx]), pe)
                    n_calib[key] = len(idx)
                for method, pv in variants.items():
                    for s_name, m in [("pooled", np.ones(len(ye), bool))] + \
                            ([(s, se == s) for s in np.unique(se)] if len(np.unique(se)) > 1 else []):
                        if len(np.unique(ye[m])) < 2:
                            continue
                        rows.append({"shift": label, "pair": pair, "model": name, "method": method,
                                     "n_calibration": n_calib[method], "site": s_name, **metrics(ye[m], pv[m])})
                    curves[(shift, pair, name, method)] = (ye, pv)
    return pd.DataFrame(rows), curves


def reliability_plot(curves, keys, titles, path, n_bins=10):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    rows = len(keys)
    fig, axes = plt.subplots(rows, len(keys[0]), figsize=(3.2 * len(keys[0]), 3.0 * rows), squeeze=False)
    for i, row in enumerate(keys):
        for j, group in enumerate(row):
            ax = axes[i][j]
            ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
            for key, lab in group:
                if key not in curves:
                    continue
                y, p = curves[key]
                b = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
                xs = [p[b == k].mean() for k in range(n_bins) if (b == k).sum() >= 5]
                ys = [y[b == k].mean() for k in range(n_bins) if (b == k).sum() >= 5]
                ax.plot(xs, ys, marker="o", ms=3, lw=1.2,
                        label=f"{lab} (ECE {expected_calibration_error(y, p):.2f})")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_title(titles[i][j], fontsize=9)
            ax.legend(fontsize=6.5, frameon=False, loc="upper left")
            if j == 0:
                ax.set_ylabel("observed resistant fraction")
            if i == rows - 1:
                ax.set_xlabel("predicted risk")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lgbm", "logreg", "mlp"])
    ap.add_argument("--shifts", nargs="+", default=["temporal", "cross_site", "combined"])
    ap.add_argument("--out", default=str(results_dir("calibration")))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    wa, cA = within_A(a.models)
    wa.round(4).to_csv(out / "calibration_within_A.csv", index=False)
    print("\nWithin DRIAMS-A (5-fold, cross-fitted recalibration)\n", wa.round(3).to_string(index=False))

    sh, cS = under_shift(a.models, a.shifts)
    if len(sh):
        sh.round(4).to_csv(out / "calibration_shift.csv", index=False)
        pooled = sh[sh.site == "pooled"].pivot_table(index=["shift", "pair", "model"], columns="method", values="ece")
        pooled.round(3).to_csv(out / "calibration_shift_ece_pooled.csv")
        print("\nUnder shift: ECE on the 80% evaluation part (pooled over sites)\n", pooled.round(3).to_string())

    for name in a.models:   # one reliability figure per model: rows = pairs, columns = A / temporal / cross-site
        keys, titles = [], []
        for pair in PAIRS:
            short = pair.split("_")[0] + ". " + pair.split("_")[1]
            tgt = [k for k in cS if k[1] == pair and k[2] == name and k[3] == "target_platt_all"]
            keys.append([
                [((pair, name, "raw"), "raw"), ((pair, name, "isotonic"), "isotonic (cross-fitted)")],
                [(("temporal", pair, name, "raw"), "raw"), (("temporal", pair, name, "source_platt"), "A-calibrated")]
                + [(k, "target Platt (all pool)") for k in tgt if k[0] == "temporal"],
                [(("cross_site", pair, name, "raw"), "raw"), (("cross_site", pair, name, "source_platt"), "A-calibrated")]
                + [(k, "target Platt (all pool)") for k in tgt if k[0] == "cross_site"],
            ])
            titles.append([f"{short}: DRIAMS-A CV", f"{short}: A 2015-17 -> 2018", f"{short}: A 2018 -> B/C/D"])
        reliability_plot({**cA, **cS}, keys, titles, out / f"reliability_{name}.png")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
