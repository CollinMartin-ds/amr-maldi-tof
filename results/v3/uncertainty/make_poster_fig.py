"""Poster figure for RQ (d): reads the saved uncertainty outputs, refits nothing.

Panel A: risk-coverage for S. aureus within DRIAMS-A, single model vs ensemble.
Panel B: conformal coverage of resistant isolates per setting, against the 95% target.

Run:  python results/v3/uncertainty/make_poster_fig.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from amr.uncertainty import confidences, coverage_at_error, risk_coverage  # noqa: E402

# Dark2, as in the poster's other figures (LightGBM teal, MLP purple)
MODEL_COLOR = {"lgbm": "#1b9e77", "mlp": "#7570b3"}
MODEL_NAME = {"lgbm": "LightGBM", "mlp": "MLP"}
RED = "#b42318"
PAIRS = {
    "S_aureus_oxacillin": ("S. aureus", "o"),
    "E_coli_ceftriaxone": ("E. coli", "s"),
    "K_pneumoniae_ceftriaxone": ("K. pneumoniae", "^"),
}
SETTINGS = {"within_A": "Within A", "temporal": "Time\nshift", "cross_site": "Hospital\nshift", "combined": "Time +\nhospital"}

plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 17, "axes.titleweight": "bold", "axes.labelsize": 16,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
    "axes.spines.top": False, "axes.spines.right": False,
})


def ci(s):
    """'0.956 [0.931, 0.978]' -> (0.956, 0.931, 0.978)."""
    v, rest = s.split(" [")
    lo, hi = rest.rstrip("]").split(", ")
    return float(v), float(lo), float(hi)


def panel_risk(ax):
    prev = None
    for model in ["lgbm", "mlp"]:
        pr = dict(np.load(HERE / "preds" / f"within_A_S_aureus_oxacillin_{model}.npz"))
        prev = pr["y"].mean()
        conf = confidences(pr)
        for score, ls, lab in [("single_conf", "-", "single model"), ("ens_total", "--", "ensemble")]:
            c, pred = conf[score]
            correct = (pred == pr["y"]).astype(float)
            cov, risk, _ = risk_coverage(correct, c)
            keep = cov >= 0.05  # the first few answers are too few to give a stable error rate
            ax.plot(cov[keep] * 100, risk[keep] * 100, ls=ls, lw=2.6, color=MODEL_COLOR[model])
            if score == "single_conf":
                x = coverage_at_error(correct, c) * 100
                ax.plot([x, x], [0, 5], color=MODEL_COLOR[model], lw=1.6, ls="--", alpha=0.8)
                ax.plot(x, 5, "o", ms=12, color=MODEL_COLOR[model], mec="white", mew=1.5, zorder=5)
                ax.text(x + (-1.2 if model == "lgbm" else 1.2), 0.5, f"{x:.0f}%", ha="right" if model == "lgbm" else "left",
                        fontsize=16, fontweight="bold", color=MODEL_COLOR[model])
    ax.axhline(5, color="black", lw=1.4, ls=":")
    ax.text(2, 5.25, "5% error target", fontsize=13, va="bottom")
    ax.axhline(prev * 100, color="0.45", lw=1.4, ls=":")
    ax.text(2, prev * 100 + 0.25, f"always say 'susceptible' ({prev * 100:.0f}% error)", fontsize=13,
            va="bottom", color="0.35")
    ax.set_xlim(0, 101)
    ax.set_ylim(0, 16)
    ax.set_xlabel("Isolates the model answers (%)")
    ax.set_ylabel("Error among answered (%)")
    ax.set_title("A. Abstaining cuts errors (S. aureus, within A)", loc="left")
    h = [plt.Line2D([], [], color=MODEL_COLOR[m], lw=3, label=MODEL_NAME[m]) for m in MODEL_COLOR]
    h += [plt.Line2D([], [], color="0.25", lw=2.6, ls=ls, label=lab) for ls, lab in [("-", "single model"), ("--", "ensemble")]]
    ax.legend(handles=h, loc="upper left", frameon=False, ncol=4, columnspacing=1.2, handlelength=2.2)
    ax.grid(axis="y", ls="--", alpha=0.35)


def panel_conformal(ax):
    t = pd.read_csv(HERE / "table_conformal.csv")
    t = t[t.site == "pooled"]
    xs = {s: i for i, s in enumerate(SETTINGS)}
    offsets = np.linspace(-0.3, 0.3, 6)
    k = 0
    for pair, (pname, marker) in PAIRS.items():
        for model in ["lgbm", "mlp"]:
            col = MODEL_COLOR[model]
            degenerate = pair.startswith("K_")
            for s in SETTINGS:
                row = t[(t.setting == s) & (t.pair == pair) & (t.model == model)]
                if row.empty:
                    continue
                v, lo, hi = ci(row.coverage_R.iloc[0])
                x = xs[s] + offsets[k]
                ax.errorbar(x, v * 100, yerr=[[(v - lo) * 100], [(hi - v) * 100]], fmt="none",
                            ecolor=col, elinewidth=1.6, alpha=0.45 if degenerate else 0.8)
                ax.plot(x, v * 100, marker=marker, ms=11, ls="none", mew=2,
                        mfc="white" if degenerate else col, mec=col, alpha=0.6 if degenerate else 1)
            k += 1
    ax.axhline(95, color="black", lw=1.4, ls=":")
    ax.text(len(SETTINGS) - 0.45, 95, "95%\ntarget", fontsize=13, ha="left", va="center", clip_on=False)
    ax.axvspan(-0.5, 0.5, color="0.93", zorder=0)
    ax.set_xticks(range(len(SETTINGS)), list(SETTINGS.values()))
    ax.set_xlim(-0.5, len(SETTINGS) - 0.5)
    ax.set_ylim(50, 102)
    ax.set_ylabel("Resistant isolates whose\nprediction set includes R (%)")
    ax.set_title("B. Conformal guarantee breaks under shift", loc="left")
    ax.grid(axis="y", ls="--", alpha=0.35)
    # legend: shape = pair, colour = model
    h = [plt.Line2D([], [], marker=m, ls="none", ms=11, mew=2, mec="0.3",
                    mfc="white" if p.startswith("K_") else "0.3", label=n + (" (hollow)" if p.startswith("K_") else ""))
         
         for p, (n, m) in PAIRS.items()]
    h += [plt.Line2D([], [], marker="s", ls="none", ms=11, color=MODEL_COLOR[m], label=MODEL_NAME[m]) for m in MODEL_COLOR]
    h += [plt.Line2D([], [], color="0.3", lw=1.6, label="95% CI")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, ncol=3, fontsize=13,
              columnspacing=1.2)


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.05, 1]})
    panel_risk(a)
    panel_conformal(b)
    fig.tight_layout(w_pad=3)
    out = HERE / "fig_poster_uncertainty.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
