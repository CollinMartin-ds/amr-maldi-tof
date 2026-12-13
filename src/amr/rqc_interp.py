"""Standalone domain-classifier figure (fig_i1_domain_classifier) for RQ (c).

Tests whether a classifier can tell domains apart from the spectrum alone
(control: random halves of A 2018; time: A 2015-17 vs A 2018; hospital: A 2018 vs B/C/D)
and plots only the domain-classifier bar chart.

Does not touch `make_model` or `amr.rqc`, and relies only on the `.npz` files.

Usage (from repo root):
  PYTHONPATH=src python -m amr.rqc_interp
  PYTHONPATH=src python -m amr.rqc_interp --domain-model lgbm
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from amr.metrics import bootstrap_ci
from amr.config import results_dir
from amr.rqc import A_DIR, PAIRS, ROOT, SEED, XSITE_DIR

RES = results_dir("rqC")
PAIR_TITLES = {
    "S_aureus_oxacillin": "S. aureus + oxacillin",
    "E_coli_ceftriaxone": "E. coli + ceftriaxone",
    "K_pneumoniae_ceftriaxone": "K. pneumoniae + ceftriaxone",
}
GROUP_COLORS = {
    "A 2015-17": "#9e9e9e",
    "A 2018": "#252525",
    "B": "#e41a1c",
    "C": "#377eb8",
    "D": "#4daf4a",
}

plt.rcParams.update({
    "font.size": 15,
    "axes.titlesize": 17,
    "axes.labelsize": 16,
    "legend.fontsize": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out / name}.png/.pdf", flush=True)


def load_groups(pair: str):
    z = np.load(A_DIR / f"{pair}.npz", allow_pickle=True)
    X, y, year, group = (
        z["X"].astype(np.float32),
        z["y"].astype(int),
        z["year"].astype(str),
        z["group"].astype(str),
    )
    early, late = np.isin(year, ["2015", "2016", "2017"]), year == "2018"
    G = {
        "A 2015-17": (X[early], y[early], group[early]),
        "A 2018": (X[late], y[late], group[late]),
    }
    xs = np.load(XSITE_DIR / f"{pair}_cross_site.npz", allow_pickle=True)
    Xt, yt, st = xs["X_test"].astype(np.float32), xs["y_test"].astype(int), xs["site_test"].astype(str)
    for s in sorted(np.unique(st)):
        m = st == s
        G[s.replace("DRIAMS-", "")] = (
            Xt[m],
            yt[m],
            np.array([f"{s}_{i}" for i in range(m.sum())]),
        )
    return G


def domain_auc(Xa, ga, Xb, gb, cap, folds, n_boot, seed=SEED, n_jobs=4, kind="logreg"):
    rng = np.random.default_rng(seed)
    ia = rng.choice(len(Xa), min(cap, len(Xa)), replace=False)
    ib = rng.choice(len(Xb), min(cap, len(Xb)), replace=False)
    X = np.ascontiguousarray(np.vstack([Xa[ia], Xb[ib]]), dtype=np.float32)
    g = np.r_[ga[ia], gb[ib]]
    d = np.ascontiguousarray(np.r_[np.zeros(len(ia), int), np.ones(len(ib), int)], dtype=np.int32)
    oof = np.zeros(len(d))
    for tr, te in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, d, g):
        if kind == "logreg":
            m = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.01, max_iter=300, class_weight="balanced"),
            )
        else:
            m = lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=0.1,
                num_leaves=15,
                colsample_bytree=0.2,
                max_bin=63,
                class_weight="balanced",
                random_state=seed,
                verbose=-1,
                n_jobs=n_jobs,
                deterministic=False,
                force_row_wise=False,
            )
        oof[te] = m.fit(X[tr], d[tr]).predict_proba(X[te])[:, 1]
    auc = roc_auc_score(d, oof)
    _, lo, hi = (
        bootstrap_ci(d, oof, roc_auc_score, n_boot=n_boot, seed=seed)
        if n_boot
        else (auc, np.nan, np.nan)
    )
    return auc, lo, hi, len(ia), len(ib)


def run_domain(pairs, out: Path, a):
    rows = []
    for pair in pairs:
        G = load_groups(pair)
        tasks = [("control", "A 2018 (half 1)", "A 2018 (half 2)")]
        tasks += [("time", "A 2015-17", "A 2018")] + [
            ("hospital", "A 2018", s) for s in ("B", "C", "D") if s in G
        ]
        for kind, na, nb in tasks:
            t0 = time.time()
            if kind == "control":
                X, _, g = G["A 2018"]
                ug = np.unique(g)
                half = set(np.random.default_rng(SEED).choice(ug, len(ug) // 2, replace=False))
                m = np.array([x in half for x in g])
                args = (X[m], g[m], X[~m], g[~m])
            else:
                args = (G[na][0], G[na][2], G[nb][0], G[nb][2])
            auc, lo, hi, n1, n2 = domain_auc(
                *args,
                cap=a.max_per_group,
                folds=a.cv_folds,
                n_boot=a.n_boot,
                n_jobs=a.n_jobs,
                kind=a.domain_model,
            )
            rows.append({
                "pair": pair,
                "task": kind,
                "a": na,
                "b": nb,
                "n_a": n1,
                "n_b": n2,
                "auroc": auc,
                "auroc_lo": lo,
                "auroc_hi": hi,
            })
            print(
                f"   domain {pair:26s} {kind:8s} {na} vs {nb}: "
                f"AUROC {auc:.3f} [{lo:.3f}, {hi:.3f}]  ({time.time() - t0:.0f}s)",
                flush=True,
            )
    d = pd.DataFrame(rows)
    d.round(4).to_csv(out / "domain_classifier.csv", index=False)
    return d


def fig_domain(dom: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    tasks = [
        ("control", "Control\n(random halves)", "#bdbdbd"),
        ("time", "Time\nA 15-17 vs A 18", "#6baed6"),
        ("hospital:B", "A 18 vs B", GROUP_COLORS["B"]),
        ("hospital:C", "A 18 vs C", GROUP_COLORS["C"]),
        ("hospital:D", "A 18 vs D", GROUP_COLORS["D"]),
    ]
    pairs = [p for p in PAIRS if p in set(dom.pair)]
    w = 0.16
    seen = set()
    for i, pair in enumerate(pairs):
        for j, (key, lab, col) in enumerate(tasks):
            kind, _, site = key.partition(":")
            r = dom[(dom.pair == pair) & (dom.task == kind) & ((dom.b == site) if site else True)]
            if not len(r):
                continue
            r = r.iloc[0]
            ax.bar(
                i + (j - 2) * w,
                r.auroc,
                w * 0.9,
                color=col,
                edgecolor="white",
                yerr=[[max(r.auroc - r.auroc_lo, 0)], [max(r.auroc_hi - r.auroc, 0)]]
                if np.isfinite(r.auroc_lo)
                else None,
                error_kw={"capsize": 3, "elinewidth": 1.5},
                label=lab.replace("\n", " ") if lab not in seen else None,
            )
            seen.add(lab)
    ax.axhline(0.5, color="#555555", ls=":", lw=1.5)
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels([PAIR_TITLES[p] for p in pairs], fontsize=13)
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("AUROC of telling the domains apart")
    ax.set_title("Can a classifier detect the shift?", fontweight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=13)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, out, "fig_i1_domain_classifier")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", default=PAIRS, choices=PAIRS)
    ap.add_argument("--res", default=str(RES))
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--domain-model", default="logreg", choices=["logreg", "lgbm"])
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--max-per-group", type=int, default=1500)
    a = ap.parse_args()

    res = Path(a.res)
    out = res / "interp"
    out.mkdir(parents=True, exist_ok=True)
    dom = run_domain(a.pairs, out, a)
    fig_domain(dom, out)


if __name__ == "__main__":
    main()


