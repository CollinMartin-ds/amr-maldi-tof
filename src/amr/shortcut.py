"""Shortcut test: can a model tell from the spectrum alone which hospital (or which year) it came from?

If it can, the spectra carry site/batch signatures that a resistance model may also pick up, which is a
mechanism for the cross-site drop in RQ (c). Year and site are confounded across DRIAMS-A and B/C/D, so the
site test uses 2018 spectra only (the only year all sites share).

  site : per species, DRIAMS-A 2018 vs DRIAMS-B/C/D 2018, multiclass
  year : per species, DRIAMS-A 2016 vs 2017 vs 2018 (2015 is too small), multiclass

5-fold stratified CV, grouped by case where case IDs exist (DRIAMS-A); B/C/D spectra are their own group.
Models: L2 logistic regression (standardised bins) and LightGBM. A second logistic regression on
total-intensity-normalised spectra checks that the signal is not just overall intensity.

Usage (repo root):  PYTHONPATH=src python -m amr.shortcut
Output: results/shortcut/shortcut_results.csv, confusion_*.csv, shortcut.png
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PAIRS = ["S_aureus_oxacillin", "E_coli_ceftriaxone", "K_pneumoniae_ceftriaxone"]
ROOT = Path(__file__).resolve().parents[2]
SEED = 0


def site_data(pair):
    a = np.load(ROOT / "data/processed/DRIAMS-A" / f"{pair}.npz", allow_pickle=True)
    m = a["year"].astype(str) == "2018"
    xs = np.load(ROOT / "data" / f"{pair}_cross_site.npz", allow_pickle=True)
    X = np.vstack([a["X"][m], xs["X_test"]]).astype(np.float32)
    lab = np.r_[np.full(m.sum(), "DRIAMS-A"), xs["site_test"].astype(str)]
    grp = np.r_[a["group"][m].astype(str), np.char.add("other_", np.arange(len(xs["site_test"])).astype(str))]
    return X, lab, grp


def year_data(pair):
    a = np.load(ROOT / "data/processed/DRIAMS-A" / f"{pair}.npz", allow_pickle=True)
    yr = a["year"].astype(str)
    m = np.isin(yr, ["2016", "2017", "2018"])
    return a["X"][m].astype(np.float32), yr[m], a["group"][m].astype(str)


def models():
    return {
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000)),
        "lgbm": lambda: lgb.LGBMClassifier(n_estimators=150, learning_rate=0.1, class_weight="balanced",
                                           random_state=SEED, verbose=-1, n_jobs=-1, deterministic=True,
                                           force_row_wise=True),
        "logreg_tic": lambda: make_pipeline(_TIC(), StandardScaler(), LogisticRegression(C=0.01, max_iter=1000)),
    }


class _TIC:
    """Total-ion-current normalisation: every spectrum sums to 1."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X / np.clip(X.sum(1, keepdims=True), 1e-12, None)

    def fit_transform(self, X, y=None):
        return self.transform(X)

    def get_params(self, deep=True):
        return {}

    def set_params(self, **p):
        return self


def cv_eval(X, lab, grp, make):
    classes = np.unique(lab)
    P = np.zeros((len(lab), len(classes)))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, lab, grp):
        assert not set(grp[tr]) & set(grp[te])
        m = make().fit(X[tr], lab[tr])
        P[te] = m.predict_proba(X[te])[:, [list(m.classes_).index(c) for c in classes]]
    pred = classes[P.argmax(1)]
    return {
        "balanced_accuracy": balanced_accuracy_score(lab, pred),
        "chance_balanced_accuracy": 1 / len(classes),
        "macro_auroc_ovr": roc_auc_score(lab, P, multi_class="ovr", average="macro", labels=classes),
        **{f"recall_{c}": float(np.mean(pred[lab == c] == c)) for c in classes},
        **{f"n_{c}": int((lab == c).sum()) for c in classes},
    }, pd.DataFrame(confusion_matrix(lab, pred, labels=classes), index=[f"true {c}" for c in classes],
                    columns=[f"pred {c}" for c in classes])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["site", "year"])
    ap.add_argument("--pairs", nargs="+", default=PAIRS)
    ap.add_argument("--models", nargs="+", default=["logreg", "lgbm", "logreg_tic"])
    ap.add_argument("--out", default=str(ROOT / "results/shortcut"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in a.tasks:
        for pair in a.pairs:
            X, lab, grp = site_data(pair) if task == "site" else year_data(pair)
            for name in a.models:
                t0 = time.time()
                r, cm = cv_eval(X, lab, grp, models()[name])
                rows.append({"task": task, "pair": pair, "model": name, **r})
                cm.to_csv(out / f"confusion_{task}_{pair}_{name}.csv")
                print(f"{task:4s} {pair:26s} {name:10s} balanced acc {r['balanced_accuracy']:.3f} "
                      f"(chance {r['chance_balanced_accuracy']:.3f})  macro AUROC {r['macro_auroc_ovr']:.3f}  "
                      f"({time.time() - t0:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(out / "shortcut_results.csv", index=False)
    plot(pd.DataFrame(rows), out)


def plot(d, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    tasks = list(d.task.unique())
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.5 * len(tasks), 3.8), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        s = d[d.task == task]
        pairs, mods = list(s.pair.unique()), list(s.model.unique())
        w = 0.8 / len(mods)
        for i, mname in enumerate(mods):
            v = [s[(s.pair == p) & (s.model == mname)].balanced_accuracy.mean() for p in pairs]
            ax.bar(np.arange(len(pairs)) + i * w - 0.4 + w / 2, v, w, label=mname)
        ax.axhline(s.chance_balanced_accuracy.max(), ls="--", c="grey", lw=1, label="chance")
        ax.set_xticks(range(len(pairs)))
        ax.set_xticklabels([p.split("_")[0] + ". " + p.split("_")[1] for p in pairs], fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_ylabel("balanced accuracy (5-fold CV)")
        ax.set_title({"site": "Which hospital? (2018 only)", "year": "Which year? (DRIAMS-A)"}[task])
    axes[0][-1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "shortcut.png", dpi=200)


if __name__ == "__main__":
    main()
