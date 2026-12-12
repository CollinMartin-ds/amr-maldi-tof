"""Poster figures for RQ (c): generalisation over time and across hospitals.

Reads the files written by `python -m amr.rqc` (results/rqC/rqc_long.csv and table_gap_recovered.csv) and writes
poster-sized PNG (300 dpi) + PDF into results/rqC/figures/.

  fig1_shift_degradation   AUROC (95% CI) in-distribution / temporal / hospital / combined, with the drop annotated
  fig2_per_hospital        per-hospital AUROC heatmap; dark navy = below chance, dagger = <30 resistant cases
  fig3_recovery_grid       recovery for ALL shifts x ALL pairs (rows = pairs + overall, columns = shifts): zero-shot, z-score,
                           fine-tune and target-only as the number of target labels grows
  fig4_gap_recovered       share of the lost AUROC that each adaptation method wins back
  fig5_spectra_pca         PCA of the spectra coloured by hospital / period (why the shift happens)
  fig0_setup               schematic of the three shifts and the four methods
  fig6_recovery_bars       (optional) bar version of the recovery for one shift, with CIs per model (--shift)

Usage (repo root):
  PYTHONPATH=src python -m amr.rqc_figures                      # everything
  PYTHONPATH=src python -m amr.rqc_figures --only 1 3
  PYTHONPATH=src python -m amr.rqc_figures --only 6 --shift cross_site
Run `python -m amr.rqc --tables-only` first if table_gap_recovered.csv is missing.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/rqC"
A_DIR = ROOT / "data/processed/DRIAMS-A"
XSITE_DIR = ROOT / "data"

PAIRS = ["S_aureus_oxacillin", "E_coli_ceftriaxone", "K_pneumoniae_ceftriaxone"]
PAIR_TITLES = {
    "S_aureus_oxacillin": "S. aureus + oxacillin",
    "E_coli_ceftriaxone": "E. coli + ceftriaxone",
    "K_pneumoniae_ceftriaxone": "K. pneumoniae + ceftriaxone",
}
MODELS = ["lgbm", "logreg", "mlp"]
MODEL_LABELS = {"lgbm": "LightGBM", "logreg": "Logistic regr.", "mlp": "MLP"}
# Shades of blue: dark navy, medium royal blue, soft sky blue
MODEL_COLORS = {"lgbm": "#08306b", "logreg": "#2171b5", "mlp": "#6baed6"}

SHIFTS = ["indist", "temporal", "cross_site", "combined"]
SHIFT_LABELS = {
    "indist": "In-distribution\nDRIAMS-A\nreference",
    "temporal": "Time\nA 15-17\n→ A 18",
    "cross_site": "Hospital\nA 18\n→ B/C/D",
    "combined": "Time + hospital\nA 15-17\n→ B/C/D",
}
SHIFT_SHORT = {
    "cross_site": "Hospital shift (A 2018 → B/C/D 2018)",
    "combined": "Time + hospital shift (A 2015-17 → B/C/D 2018)",
    "temporal": "Time shift (A 2015-17 → A 2018)",
}
# Shades of blue progression from light ice-blue to deep navy
METHOD_COLORS = {
    "zero": "#c6dbef",
    "z": "#9ecae1",
    "ft50": "#4292c6",
    "ft20": "#08519c",
    "to20": "#08306b",
}
MIN_POS = 30   # per-hospital cells with fewer resistant cases get a dagger

plt.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 19,
    "axes.labelsize": 17,
    "xtick.labelsize": 14,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
})


# ----------------------------------------------------------------------------- loading
def _base(label: pd.Series) -> pd.Series:
    return label.str.replace("_casesplit", "", regex=False).str.replace("_nolocked", "", regex=False)


def load_long(res: Path, nolocked: bool = False) -> pd.DataFrame:
    """Long results with a normalised `base` shift name. Picks the nolocked or the normal variant and, where a
    per-spectrum and a per-case adaptation split both exist, keeps the per-case one."""
    d = pd.read_csv(res / "rqc_long.csv")
    d["base"] = _base(d["shift"])
    d["cs"] = d["shift"].str.contains("_casesplit")
    d = d[(d["shift"].str.endswith("_nolocked") == nolocked) | (d["base"] == "indist")]
    key = ["base", "pair", "model", "method", "budget", "eval_set", "site"]
    d = d.sort_values("cs", ascending=False).drop_duplicates(key).drop(columns="cs")
    if "indist" not in set(d["base"]):   # no like-for-like run: use the tuning outer-CV mean ± sd instead
        d = pd.concat([d, _cv_reference_rows()], ignore_index=True)
    return d


def _cv_reference_rows() -> pd.DataFrame:
    """In-distribution rows from frozen_params.csv (outer_auroc_mean ± outer_auroc_std; the error bar is 1 sd)."""
    p = ROOT / "results/weis2022_v2/DRIAMS-A/frozen_params.csv"
    if not p.exists():
        print("  note: no indist rows and no frozen_params.csv -> figures drawn without the in-distribution reference")
        return pd.DataFrame()
    fp = pd.read_csv(p)
    print("  note: in-distribution reference = DRIAMS-A outer-CV mean ± sd from frozen_params.csv")
    return pd.DataFrame({
        "shift": "indist",
        "base": "indist",
        "pair": fp["pair"],
        "model": fp["model"].replace({"lightgbm": "lgbm"}),
        "method": "0_zero_shot",
        "budget": "-",
        "eval_set": "full_target",
        "site": "pooled",
        "auroc": fp["outer_auroc_mean"],
        "auroc_lo": fp["outer_auroc_mean"] - fp["outer_auroc_std"],
        "auroc_hi": fp["outer_auroc_mean"] + fp["outer_auroc_std"],
        "n_pos": np.nan,
    })


def _val(sub: pd.DataFrame, col: str = "auroc"):
    return float(sub[col].iloc[0]) if len(sub) else np.nan


def _err(v, lo, hi):
    return [[max(v - lo, 0) if np.isfinite(lo) else 0], [max(hi - v, 0) if np.isfinite(hi) else 0]]


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out / name}.png/.pdf")


# ----------------------------------------------------------------------------- fig 1
def fig_shift(d, out):
    f = d[(d.eval_set == "full_target") & (d.site == "pooled") & (d.method == "0_zero_shot")]
    shifts = [s for s in SHIFTS if s in set(f.base)]
    has_cv = bool(f[f.base == "indist"].n_pos.isna().all()) if "indist" in shifts else False
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.6), sharey=True)
    w = 0.26
    for ax, pair in zip(axes, PAIRS):
        top = {}
        for j, m in enumerate(MODELS):
            for i, s in enumerate(shifts):
                r = f[(f.base == s) & (f.pair == pair) & (f.model == m)]
                if not len(r):
                    continue
                v, lo, hi = _val(r), _val(r, "auroc_lo"), _val(r, "auroc_hi")
                ax.bar(
                    i + (j - 1) * w,
                    v,
                    w * 0.92,
                    color=MODEL_COLORS[m],
                    edgecolor="white",
                    yerr=_err(v, lo, hi),
                    error_kw={"elinewidth": 1.8, "capsize": 4, "ecolor": "#08306b"},
                    label=MODEL_LABELS[m] if (i == 0 and pair == PAIRS[0]) else None,
                )
                top[i] = max(top.get(i, 0), hi if np.isfinite(hi) else v)
        if "indist" in shifts:   # annotate the mean drop vs the in-distribution reference
            ref = f[(f.base == "indist") & (f.pair == pair)].auroc.mean()
            for i, s in enumerate(shifts):
                if s != "indist" and i in top:
                    delta = f[(f.base == s) & (f.pair == pair)].auroc.mean() - ref
                    ax.text(
                        i,
                        top[i] + 0.012,
                        f"{delta:+.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=17,
                        fontweight="bold",
                        color="#08306b" if delta < -0.05 else "#2171b5",
                    )
        ax.axhline(0.5, color="#4292c6", ls=":", lw=1.6, label="Chance (0.5)" if pair == PAIRS[0] else None)
        ax.set_title(PAIR_TITLES[pair], fontweight="bold")
        ax.set_xticks(range(len(shifts)))
        ax.set_xticklabels([SHIFT_LABELS[s] for s in shifts])
        ax.set_ylim(0.4, 1.0)
        ax.grid(axis="y", ls="--", alpha=0.35, color="#9ecae1")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("AUROC (95% bootstrap CI)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.text(
        0.5,
        -0.02,
        "Numbers above the bars: mean AUROC change over the three models vs in-distribution. Error bars: 95% bootstrap CI "
        "(in-distribution from CV: ±1 sd)." if has_cv else "Numbers above the bars: mean AUROC change over the three models vs in-distribution.",
        ha="center",
        fontsize=14,
        color="#08306b",
    )
    fig.tight_layout()
    _save(fig, out, "fig1_shift_degradation")


# ----------------------------------------------------------------------------- fig 2
def fig_hospital(d, out):
    f = d[(d.eval_set == "full_target") & (d.site.isin(["DRIAMS-B", "DRIAMS-C", "DRIAMS-D"])) & (d.method == "0_zero_shot")]
    shifts = [s for s in ("cross_site", "combined") if s in set(f.base)]
    if not shifts:
        print("  fig2 skipped: no per-hospital rows")
        return
    rows = [(p, m) for p in PAIRS for m in MODELS]
    sites = ["DRIAMS-B", "DRIAMS-C", "DRIAMS-D"]
    fig, axes = plt.subplots(1, len(shifts), figsize=(8.8 * len(shifts) + 1.6, 9), sharey=True)
    axes = np.atleast_1d(axes)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#e8f1fa")
    for ax, s in zip(axes, shifts):
        M, P = np.full((len(rows), 3), np.nan), np.zeros((len(rows), 3))
        for i, (p, m) in enumerate(rows):
            for j, site in enumerate(sites):
                r = f[(f.base == s) & (f.pair == p) & (f.model == m) & (f.site == site)]
                if len(r):
                    M[i, j], P[i, j] = _val(r), _val(r, "n_pos")
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0.35, vmax=0.9, aspect="auto")
        for i in range(len(rows)):
            for j in range(3):
                if np.isfinite(M[i, j]):
                    txt_color = "white" if M[i, j] >= 0.65 else "#08306b"
                    ax.text(
                        j,
                        i,
                        f"{M[i, j]:.2f}" + ("†" if P[i, j] < MIN_POS else ""),
                        ha="center",
                        va="center",
                        fontsize=16,
                        fontweight="bold" if M[i, j] < 0.5 else "normal",
                        color=txt_color,
                    )
                else:
                    ax.text(j, i, "n/a", ha="center", va="center", fontsize=13, color="#4292c6")
        for k in (2.5, 5.5):
            ax.axhline(k, color="white", lw=5)
        ax.set_xticks(range(3))
        ax.set_xticklabels([x.replace("DRIAMS-", "") for x in sites], fontsize=18, fontweight="bold")
        ax.set_xlabel("Target hospital")
        ax.set_title(SHIFT_SHORT[s], fontsize=16, fontweight="bold")
        ax.spines[:].set_visible(False)
    short = {"S_aureus_oxacillin": "S. aureus", "E_coli_ceftriaxone": "E. coli", "K_pneumoniae_ceftriaxone": "K. pneumoniae"}
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{short[p]} · {MODEL_LABELS[m]}" for p, m in rows])
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label("AUROC  (lighter = lower, deeper blue = higher)")
    fig.text(
        0.5,
        0.01,
        f"† fewer than {MIN_POS} resistant cases in that hospital: interpret with care.   n/a: pair not measured there.",
        ha="center",
        fontsize=14,
        color="#08306b",
    )
    _save(fig, out, "fig2_per_hospital")


# ----------------------------------------------------------------------------- fig 6 (optional recovery bars)
def fig_recovery(d, out, shift="cross_site"):
    f = d[(d.eval_set == "eval80") & (d.site == "pooled") & (d.base == shift)]
    if not len(f):
        print(f"  fig6 skipped: no recovery rows for {shift}")
        return
    spec = [
        ("zero", "0_zero_shot", "-", "Zero-shot"),
        ("z", "1_zscore", "-", "Z-score alignment"),
        ("ft50", "2_finetune", "k=50", "Fine-tune, 50 labels"),
        ("ft20", "2_finetune", "20pct", "Fine-tune, 20% of labels"),
        ("to20", "3_target_only", "20pct", "Target-only, 20% of labels"),
    ]
    ref = d[(d.eval_set == "full_target") & (d.site == "pooled") & (d.base == "indist")]
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.6), sharey=True)
    w = 0.16
    for ax, pair in zip(axes, PAIRS):
        for mi, m in enumerate(MODELS):
            for si, (key, meth, bud, lab) in enumerate(spec):
                r = f[(f.pair == pair) & (f.model == m) & (f.method == meth)]
                r = r[r.budget.str.startswith("20pct")] if bud == "20pct" else r[r.budget == bud]
                if not len(r):
                    continue
                v, lo, hi = _val(r), _val(r, "auroc_lo"), _val(r, "auroc_hi")
                ax.bar(
                    mi + (si - 2) * w,
                    v,
                    w * 0.9,
                    color=METHOD_COLORS[key],
                    edgecolor="white",
                    yerr=_err(v, lo, hi),
                    error_kw={"elinewidth": 1.5, "capsize": 3, "ecolor": "#08306b"},
                    label=lab if (mi == 0 and pair == PAIRS[0]) else None,
                )
        rv = ref[ref.pair == pair].auroc.mean()
        if np.isfinite(rv):
            ax.axhline(rv, color="#08306b", ls="--", lw=1.8, label="In-distribution (mean of models)" if pair == PAIRS[0] else None)
        ax.axhline(0.5, color="#4292c6", ls=":", lw=1.6, label="Chance (0.5)" if pair == PAIRS[0] else None)
        ax.set_xticks(range(3))
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS])
        ax.set_title(PAIR_TITLES[pair], fontweight="bold")
        ax.set_ylim(0.4, 1.0)
        ax.grid(axis="y", ls="--", alpha=0.35, color="#9ecae1")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("AUROC on held-out 80% of target (95% CI)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.suptitle(SHIFT_SHORT.get(shift, shift), y=1.13, fontsize=19, fontweight="bold")
    fig.tight_layout()
    _save(fig, out, f"fig6_recovery_bars_{shift}")


# ----------------------------------------------------------------------------- fig 3 (grid)
GRID_SHIFTS = [
    ("temporal", "Time\nA 2015-17 → A 2018"),
    ("cross_site", "Hospital\nA 2018 → B/C/D 2018"),
    ("combined", "Time + hospital\nA 2015-17 → B/C/D 2018"),
]
# Shades of blue for recovery grid methods
GRID_C = {
    "ft": "#08519c",    # deep blue: fine-tune source model
    "to": "#6baed6",    # medium-light blue: target-only (from scratch)
    "zero": "#08306b",  # dark navy: zero-shot
    "z": "#4292c6",     # medium blue: z-score alignment
}


def _curves(f, pair, shift):
    """{model: dict(zero, z, ft=[k1,k2,20%], to=[k1,k2,20%])} on the 80% eval part; np.nan where missing."""
    out, ks = {}, None
    for m in MODELS:
        g = f[(f.base == shift) & (f.model == m) & ((f.pair == pair) if pair else True)]
        if pair is None:   # overall row: one curve per pair x model
            parts = [(pp, g[g.pair == pp]) for pp in PAIRS]
        else:
            parts = [(pair, g)]
        for pp, gg in parts:
            def one(method, budget=None, prefix=None):
                r = gg[(gg.method == method) & ((gg.budget == budget) if budget else True)]
                if prefix:
                    r = r[r.budget.str.startswith(prefix)]
                return float(r.auroc.iloc[0]) if len(r) else np.nan
            kb = sorted({b for b in gg.budget.unique() if b.startswith("k=")}, key=lambda b: int(b[2:]))[:2]
            ks = ks or [b[2:] for b in kb]
            seq = [kb[0] if len(kb) > 0 else None, kb[1] if len(kb) > 1 else None]
            out[(pp, m)] = dict(
                zero=one("0_zero_shot", "-"),
                z=one("1_zscore", "-"),
                ft=[one("2_finetune", b) if b else np.nan for b in seq] + [one("2_finetune", prefix="20pct")],
                to=[one("3_target_only", b) if b else np.nan for b in seq] + [one("3_target_only", prefix="20pct")],
            )
    return out, ks or ["25", "50"]


def fig_recovery_grid(d, out):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN slice: target-only has no point at 0 labels
        _recovery_grid(d, out)


def _recovery_grid(d, out):
    f = d[(d.eval_set == "eval80") & (d.site == "pooled")]
    ref = d[(d.eval_set == "full_target") & (d.site == "pooled") & (d.base == "indist")]
    shifts = [(k, t) for k, t in GRID_SHIFTS if k in set(f.base)]
    if not shifts:
        print("  fig3 grid skipped: no recovery rows")
        return
    rows = [(p, PAIR_TITLES[p]) for p in PAIRS if p in set(f.pair)] + [(None, "All pairs")]
    fig, axes = plt.subplots(len(rows), len(shifts), figsize=(6.3 * len(shifts), 4.2 * len(rows)), sharey=True, sharex=True, squeeze=False)
    x = np.arange(4)
    for i, (pair, rlab) in enumerate(rows):
        for j, (shift, slab) in enumerate(shifts):
            ax = axes[i, j]
            cur, ks = _curves(f, pair, shift)
            cs = list(cur.values())
            if not cs:
                ax.axis("off")
                continue
            zero = np.array([c["zero"] for c in cs])
            zsc = np.array([c["z"] for c in cs])
            ft = np.array([[c["zero"]] + c["ft"] for c in cs])      # x = 0, k1, k2, 20%
            to = np.array([[np.nan] + c["to"] for c in cs])
            for arr, col, lab, ls, mk in (
                (ft, GRID_C["ft"], "Fine-tune source model", "-", "o"),
                (to, GRID_C["to"], "Target-only (from scratch)", "--", "s"),
            ):
                mean = np.nanmean(arr, 0)
                ax.fill_between(x, np.nanmin(arr, 0), np.nanmax(arr, 0), color=col, alpha=0.15, lw=0)
                ax.plot(x, mean, color=col, ls=ls, marker=mk, ms=8, lw=2.6, label=lab if (i == 0 and j == 0) else None)
            for xv, arr, col, mk, lab in (
                (-0.09, zero, GRID_C["zero"], "o", "Zero-shot"),
                (0.09, zsc, GRID_C["z"], "D", "Z-score alignment"),
            ):
                ax.errorbar(
                    xv,
                    np.nanmean(arr),
                    yerr=[[np.nanmean(arr) - np.nanmin(arr)], [np.nanmax(arr) - np.nanmean(arr)]],
                    fmt=mk,
                    color=col,
                    ms=11,
                    mec="#08306b",
                    mew=1.2,
                    capsize=4,
                    elinewidth=1.6,
                    zorder=4,
                    label=lab if (i == 0 and j == 0) else None,
                )
            rv = ref[(ref.pair == pair) if pair else slice(None)].auroc.mean() if len(ref) else np.nan
            if np.isfinite(rv):
                ax.axhline(rv, color="#08306b", ls="--", lw=1.6, label="In-distribution" if (i == 0 and j == 0) else None)
            ax.axhline(0.5, color="#9ecae1", ls=":", lw=1.5)
            ax.set_ylim(0.45, 0.95)
            ax.set_xlim(-0.4, 3.3)
            ax.set_xticks(x)
            ax.set_xticklabels(["0", ks[0], ks[1], "20%"] if len(ks) > 1 else ["0", "25", "50", "20%"])
            ax.grid(ls="--", alpha=0.35, color="#c6dbef")
            if i == 0:
                ax.set_title(slab, fontweight="bold", fontsize=17)
            if j == 0:
                ax.set_ylabel(f"{rlab}\nAUROC", fontsize=16, fontweight="bold")
            if i == len(rows) - 1:
                ax.set_xlabel("Labelled target samples")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.035), fontsize=15)
    fig.text(
        0.5,
        -0.005,
        "Lines/markers: mean over the 3 models (all pairs × models in the last row); shaded band and bars: min-max. "
        "AUROC on the held-out 80% of the target data.",
        ha="center",
        fontsize=13,
        color="#08306b",
    )
    fig.tight_layout()
    _save(fig, out, "fig3_recovery_grid")


# ----------------------------------------------------------------------------- fig 4
def fig_gap(out, res, nolocked=False, shifts=("cross_site", "combined")):
    p = res / "table_gap_recovered.csv"
    if not p.exists():
        print("  fig4 skipped: run `python -m amr.rqc --tables-only` to create table_gap_recovered.csv")
        return
    g = pd.read_csv(p)
    g["base"] = _base(g["shift"])
    g = g[g["shift"].str.endswith("_nolocked") == nolocked]
    spec = [
        ("1_zscore", "-", "Z-score\nalignment", "z"),
        ("2_finetune", "k=25", "Fine-tune\n25 labels", "ft50"),
        ("2_finetune", "k=50", "Fine-tune\n50 labels", "ft50"),
        ("2_finetune", "20pct", "Fine-tune\n20% labels", "ft20"),
        ("3_target_only", "20pct", "Target-only\n20% labels", "to20"),
    ]
    shifts = [s for s in shifts if s in set(g.base)]
    if not shifts:
        print("  fig4 skipped: no usable shifts")
        return
    fig, axes = plt.subplots(1, len(shifts), figsize=(10.5 * len(shifts), 6.6), sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    for ax, s in zip(axes, shifts):
        for i, (meth, bud, lab, ck) in enumerate(spec):
            r = g[(g.base == s) & (g.method == meth)]
            r = r[r.budget.str.startswith("20pct")] if bud == "20pct" else r[r.budget == bud]
            v = r.recovered.dropna().values
            if not len(v):
                continue
            ax.bar(i, np.median(v), 0.62, color=METHOD_COLORS[ck], edgecolor="white")
            ax.scatter(
                i + rng.uniform(-0.18, 0.18, len(v)),
                np.clip(v, -0.6, 1.3),
                s=55,
                color="#08306b",
                alpha=0.75,
                zorder=3,
            )
            ax.text(i, 1.2, f"{np.median(v):+.0%}", ha="center", fontsize=17, fontweight="bold", color="#08306b")
        ax.axhline(0, color="#08306b", lw=1.2)
        ax.axhline(1, color="#2171b5", ls="--", lw=1.8)
        ax.text(len(spec) - 0.5, 1.02, "full recovery", color="#2171b5", ha="right", fontsize=14)
        ax.set_xticks(range(len(spec)))
        ax.set_xticklabels([x[2] for x in spec], fontsize=13)
        ax.set_ylim(-0.65, 1.35)
        ax.set_yticks([-0.5, 0, 0.5, 1.0])
        ax.set_yticklabels(["-50%", "0%", "50%", "100%"])
        ax.set_title(SHIFT_SHORT[s], fontsize=16, fontweight="bold")
        ax.grid(axis="y", ls="--", alpha=0.35, color="#9ecae1")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Share of lost AUROC won back")
    fig.text(
        0.5,
        -0.03,
        "Bars: median over 3 species-drug pairs × 3 models. Dots: individual pair × model "
        "(clipped to [-60%, 130%]).\nLoss = in-distribution AUROC − zero-shot AUROC on the same held-out spectra; "
        "only cases with a loss > 0.03 count.",
        ha="center",
        fontsize=14,
        color="#08306b",
    )
    fig.tight_layout()
    _save(fig, out, "fig4_gap_recovered")


# ----------------------------------------------------------------------------- fig 5
def fig_pca(out, pair="E_coli_ceftriaxone", n_per=400, seed=0):
    from sklearn.decomposition import PCA

    fa, fx = A_DIR / f"{pair}.npz", XSITE_DIR / f"{pair}_cross_site.npz"
    if not (fa.exists() and fx.exists()):
        print(f"  fig5 skipped: need {fa} and {fx}")
        return
    z, xs = np.load(fa, allow_pickle=True), np.load(fx, allow_pickle=True)
    XA, year = z["X"].astype(np.float32), z["year"].astype(str)
    groups = {"A 2015-17": XA[np.isin(year, ["2015", "2016", "2017"])], "A 2018": XA[year == "2018"]}
    for s in np.unique(xs["site_test"].astype(str)):
        groups[s.replace("DRIAMS-", "")] = xs["X_test"][xs["site_test"].astype(str) == s].astype(np.float32)
    rng = np.random.default_rng(seed)
    X, lab = [], []
    for k, v in groups.items():
        v = v[rng.choice(len(v), min(n_per, len(v)), replace=False)]
        X.append(v / np.maximum(v.sum(1, keepdims=True), 1e-9))   # per-spectrum total-ion normalisation
        lab += [k] * len(v)
    X, lab = np.vstack(X), np.array(lab)
    pca = PCA(2, random_state=seed)
    Z = pca.fit_transform(X)
    # Shades of blue from pale ice-blue to deep navy
    colors = {
        "A 2015-17": "#c6dbef",
        "A 2018": "#9ecae1",
        "B": "#4292c6",
        "C": "#2171b5",
        "D": "#08306b",
    }
    fig, ax = plt.subplots(figsize=(9.5, 8))
    for k in colors:
        m = lab == k
        if m.any():
            ax.scatter(
                Z[m, 0],
                Z[m, 1],
                s=26,
                alpha=0.75,
                color=colors[k],
                label=f"{k} (n={m.sum()})",
                edgecolor="none",
                marker="o" if k.startswith("A") else "^",
            )
    ax.set_xlabel(f"PC 1 ({pca.explained_variance_ratio_[0]:.0%} of variance)")
    ax.set_ylabel(f"PC 2 ({pca.explained_variance_ratio_[1]:.0%} of variance)")
    ax.set_title(f"Spectra by hospital and period\n({PAIR_TITLES[pair]})", fontweight="bold")
    ax.legend(frameon=False, markerscale=1.8, title="Source", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    _save(fig, out, "fig5_spectra_pca")


# ----------------------------------------------------------------------------- fig 0
def fig_setup(out):
    fig, ax = plt.subplots(figsize=(15, 6.4))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#08306b", fs=16, bold=False, tc="#08306b"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=tc)

    rows = [
        ("Time", "DRIAMS-A\n2015-2017", "DRIAMS-A\n2018"),
        ("Hospital", "DRIAMS-A\n2018", "DRIAMS-B / C / D\n2018"),
        ("Time + hospital", "DRIAMS-A\n2015-2017", "DRIAMS-B / C / D\n2018"),
    ]
    ax.text(0.2, 6.05, "Shift", fontsize=15, color="#08306b")
    ax.text(3.9, 6.05, "Train (source)", fontsize=15, color="#08306b")
    ax.text(8.9, 6.05, "Test (target)", fontsize=15, color="#08306b")
    for i, (name, src, tgt) in enumerate(rows):
        y = 4.3 - i * 1.55
        box(0.2, y, 3.0, 1.1, name, "#eff3ff", bold=True)
        box(3.9, y, 3.6, 1.1, src, "#c6dbef")
        box(8.9, y, 3.6, 1.1, tgt, "#6baed6")
        ax.annotate("", xy=(8.8, y + 0.55), xytext=(7.6, y + 0.55), arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#08306b"))
    ax.text(13.1, 3.0, "AUROC /\nAUPRC\nwith 95%\nCI", fontsize=15, va="center", color="#08306b")
    ax.text(
        0.2,
        0.15,
        "Methods: zero-shot  ·  z-score alignment (no labels)  ·  fine-tune (25 / 50 / 20% target labels)  ·  "
        "target-only baseline.   Models: LightGBM, logistic regression, MLP.",
        fontsize=14,
        color="#08306b",
    )
    _save(fig, out, "fig0_setup")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", default=str(RES), help="results/rqC directory")
    ap.add_argument("--out", default=None, help="figure directory (default: <res>/figures)")
    ap.add_argument("--nolocked", action="store_true", help="use the *_nolocked variant of the results")
    ap.add_argument("--shift", default="cross_site", choices=["cross_site", "combined", "temporal"],
                    help="shift shown in the optional bar figure (fig 6)")
    ap.add_argument("--only", nargs="+", type=int, choices=range(7), help="figure numbers to build (default all)")
    ap.add_argument("--pca-pair", default="E_coli_ceftriaxone", choices=PAIRS)
    a = ap.parse_args()
    res = Path(a.res)
    out = Path(a.out) if a.out else res / "figures"
    want = set(a.only) if a.only else set(range(7))
    d = load_long(res, a.nolocked) if want & {1, 2, 3, 6} else None
    if 0 in want:
        fig_setup(out)
    if 1 in want:
        fig_shift(d, out)
    if 2 in want:
        fig_hospital(d, out)
    if 3 in want:
        fig_recovery_grid(d, out)
    if 4 in want:
        fig_gap(out, res, a.nolocked)
    if 5 in want:
        fig_pca(out, a.pca_pair)
    if 6 in want:
        fig_recovery(d, out, a.shift)


if __name__ == "__main__":
    main()