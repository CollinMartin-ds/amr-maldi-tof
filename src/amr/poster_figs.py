"""Poster figures for the v3 results that the poster does not show yet.

  baseline_vs_weis.png : DRIAMS-A cross-validated AUROC of our tuned baselines (v3: no hygiene samples, grouped by
                         patient) next to the numbers reported by Weis et al. (2022, Supplementary Table 3A)
  rqb_shared_vs_perpair.png : shared model minus per-pair model AUROC, within DRIAMS-A (mean +- sd over 5 folds)
                         and under the three shifts (95% paired bootstrap CI)
Output: results/v3/figures/.  Usage: PYTHONPATH=src python -m amr.poster_figs
"""
import matplotlib
import numpy as np
import pandas as pd

from amr.config import BASELINE_DIR, results_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAIRS = ["S_aureus_oxacillin", "E_coli_ceftriaxone", "K_pneumoniae_ceftriaxone"]
SHORT = {"S_aureus_oxacillin": "S. aureus\noxacillin", "E_coli_ceftriaxone": "E. coli\nceftriaxone",
         "K_pneumoniae_ceftriaxone": "K. pneumoniae\nceftriaxone"}
MODELS = [("lightgbm", "lgbm", "LightGBM", "#0b2e59"), ("logreg", "logreg", "Logistic reg.", "#2f6fae"),
          ("mlp", "mlp", "MLP", "#7fb0dd")]
WEIS = {  # Weis et al. 2022, Supplementary Table 3A, DRIAMS-A AUROC
    "S_aureus_oxacillin": {"lightgbm": 0.80, "logreg": 0.75, "mlp": 0.79},
    "E_coli_ceftriaxone": {"lightgbm": 0.74, "logreg": 0.70, "mlp": 0.68},
    "K_pneumoniae_ceftriaxone": {"lightgbm": 0.67, "logreg": 0.68, "mlp": 0.74},
}
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def baseline(out):
    cv = pd.read_csv(BASELINE_DIR / "cv_results.csv", header=[0, 1], index_col=[0, 1])
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for i, pair in enumerate(PAIRS):
        for j, (m, _, name, col) in enumerate(MODELS):
            x = i + (j - 1) * 0.22
            mean, sd = cv.loc[(pair, m), ("auroc", "mean")], cv.loc[(pair, m), ("auroc", "std")]
            ax.errorbar(x, mean, yerr=sd, fmt="o", color=col, ms=6, capsize=3, label=name if i == 0 else None)
            ax.plot(x + 0.07, WEIS[pair][m], marker="D", mfc="white", mec=col, ms=5, ls="none",
                    label="Weis et al. (2022)" if (i == 0 and j == 0) else None)
            ax.text(x, mean - sd - 0.03, f"{mean:.2f}", ha="center", fontsize=7, color=col)
    ax.axhline(0.5, color="grey", lw=0.6, ls=":")
    ax.set(xticks=range(3), xticklabels=[SHORT[p] for p in PAIRS], ylim=(0.42, 0.88),
           ylabel="AUROC (5-fold CV, mean ± sd)")
    h, lab = ax.get_legend_handles_labels()
    order = [1, 2, 3, 0]
    ax.legend([h[k] for k in order], [lab[k] for k in order], ncol=4, fontsize=7, loc="upper center",
              bbox_to_anchor=(0.5, 1.12), frameon=False)
    plt.tight_layout()
    plt.savefig(out / "baseline_vs_weis.png", dpi=300)
    plt.savefig(out / "baseline_vs_weis.pdf")
    plt.close()


def rqb(out):
    within = pd.read_csv(results_dir("rqB") / "rqb_per_fold.csv")
    shift = pd.read_csv(results_dir("rqC") / "table_shared_vs_perpair.csv")
    parse = shift["delta (shared - per-pair) [95% CI]"].str.extract(r"([+-]?[\d.]+) \[([+-]?[\d.]+), ([+-]?[\d.]+)\]").astype(float)
    shift[["d", "lo", "hi"]] = parse.values
    panels = [("Within DRIAMS-A\n(5 folds, mean ± sd)", None), ("Time\nA 2015-17 → A 2018", "temporal"),
              ("Hospital\nA 2018 → B/C/D", "cross_site"), ("Time + hospital\nA 2015-17 → B/C/D", "combined")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.9), sharey=True)
    for ax, (title, s) in zip(axes, panels):
        for i, pair in enumerate(PAIRS):
            for j, (_, m, name, col) in enumerate(MODELS):
                y = i + (j - 1) * 0.22
                if s is None:
                    d = within[(within.pair == pair) & (within.model == m)].d_auroc
                    mid, lo, hi, sig = d.mean(), d.mean() - d.std(), d.mean() + d.std(), (d < 0).all() or (d > 0).all()
                else:
                    r = shift[(shift["shift"] == s) & (shift["pair"] == pair) & (shift["model"] == m)].iloc[0]
                    mid, lo, hi, sig = r.d, r.lo, r.hi, bool(r.significant)
                ax.errorbar(mid, y, xerr=[[mid - lo], [hi - mid]], fmt="o", color=col, ms=4.5, capsize=2,
                            mfc=col if sig else "white", label=name if (i == 0 and s is None) else None)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title(title, fontsize=8)
        ax.set_xlim(-0.3, 0.2)
    axes[0].set(yticks=range(3), yticklabels=[SHORT[p].replace("\n", " ") for p in PAIRS], ylim=(2.5, -0.5))
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, fontsize=7, loc="upper center",
               bbox_to_anchor=(0.5, 1.07), frameon=False)
    fig.supxlabel("Δ AUROC, shared − per-pair model (left of 0: the shared model is worse). "
                  "Filled: same sign in every fold / 95% CI excludes 0.", fontsize=7)
    plt.tight_layout()
    plt.savefig(out / "rqb_shared_vs_perpair.png", dpi=300, bbox_inches="tight")
    plt.savefig(out / "rqb_shared_vs_perpair.pdf", bbox_inches="tight")
    plt.close()


# Hygiene shortcut, LightGBM (100 trees), 5-fold CV grouped by patient, from notebooks/eda_spectra_story.ipynb, section 5b
HYGIENE = {  # pair: (with hygiene, all test spectra; with hygiene, clinical test spectra only; without hygiene)
    "S_aureus_oxacillin": (0.886, 0.788, 0.780),
    "E_coli_ceftriaxone": (0.869, 0.739, 0.733),
    "K_pneumoniae_ceftriaxone": (0.789, 0.647, 0.625),
}


def hygiene(out):
    labels = ["Trained with hygiene samples, scored on all spectra",
              "Trained with hygiene samples, scored on clinical spectra only",
              "Trained and scored without hygiene samples"]
    cols = ["#0b2e59", "#2f6fae", "#7fb0dd"]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for i, pair in enumerate(PAIRS):
        for j, (v, col, lab) in enumerate(zip(HYGIENE[pair], cols, labels)):
            x = i + (j - 1) * 0.24
            ax.bar(x, v - 0.5, 0.22, bottom=0.5, color=col, label=lab if i == 0 else None)
            ax.text(x, v + 0.008, f"{v:.2f}", ha="center", fontsize=7, color=col)
        ax.plot(i + 0.42, WEIS[pair]["lightgbm"], marker="D", mfc="white", mec="#0b2e59", ms=5, ls="none",
                label="Weis et al. (2022), LightGBM" if i == 0 else None)
    ax.set(xticks=range(3), xticklabels=[SHORT[p] for p in PAIRS], ylim=(0.5, 0.95),
           ylabel="AUROC (bars start at 0.5)")
    h, lab = ax.get_legend_handles_labels()
    order = [1, 2, 3, 0]
    ax.legend([h[k] for k in order], [lab[k] for k in order], ncol=2, fontsize=6.5, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.set_ylim(0.5, 0.92)
    plt.tight_layout()
    plt.savefig(out / "hygiene_shortcut.png", dpi=300)
    plt.savefig(out / "hygiene_shortcut.pdf")
    plt.close()


def peaks(out):
    """Drop the top-k hospital bins (or k random bins) and refit: AUROC within A and at B/C/D (amr.importance)."""
    ab = pd.read_csv(results_dir("importance") / "ablation.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=False)
    for ax, pair in zip(axes, PAIRS):
        d = ab[ab.pair == pair]
        none = d[d.dropped == "none"]
        for kind, col, off, lab in [("hospital bins", "#0b2e59", -0.04, "Other hospitals, hospital peaks removed"),
                                    ("random bins", "#7fb0dd", 0.04, "Other hospitals, random peaks removed")]:
            e = pd.concat([none, d[d.dropped == kind]]).sort_values("k")
            x = np.arange(len(e)) + off
            ax.errorbar(x, e.cross_site_auroc, yerr=[e.cross_site_auroc - e.cross_site_lo, e.cross_site_hi - e.cross_site_auroc],
                        fmt="o-", color=col, ms=4, capsize=2, lw=1, label=lab)
        w = pd.concat([none, d[d.dropped == "hospital bins"]]).sort_values("k")
        ax.plot(np.arange(len(w)), w.within_A_cv_auroc, "s--", color="#2f6fae", ms=4, lw=1,
                label="DRIAMS-A, hospital peaks removed")
        ax.axhline(0.5, color="grey", lw=0.6, ls=":")
        ax.set(xticks=range(4), xticklabels=["0", "50", "200", "1000"], ylim=(0.42, 0.85),
               title=SHORT[pair].replace("\n", " "))
        ax.set_xlabel("bins removed", fontsize=7)
        ax.title.set_fontsize(8)
    axes[0].set_ylabel("AUROC")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, fontsize=6.5, loc="lower center",
               bbox_to_anchor=(0.5, 0.97), frameon=False)
    plt.tight_layout()
    plt.savefig(out / "peaks_removed.png", dpi=300, bbox_inches="tight")
    plt.savefig(out / "peaks_removed.pdf", bbox_inches="tight")
    plt.close()


def main():
    out = results_dir("figures")
    out.mkdir(parents=True, exist_ok=True)
    baseline(out)
    rqb(out)
    hygiene(out)
    peaks(out)
    print("written to", out)


if __name__ == "__main__":
    main()
