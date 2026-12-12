"""Which dataset version the scripts use, and where their inputs and outputs live.

  AMR_VERSION=v3 (default): DRIAMS-A without hospital-hygiene samples, splits grouped by patient
                            (data/processed/DRIAMS-A_v3, built by `python -m amr.make_v3`), baselines tuned by
                            `python -m amr.tune` into results/weis2022_v3, all other outputs under results/v3/.
  AMR_VERSION=v2          : the earlier dataset (hygiene included, grouped by case), results/weis2022_v2 and the
                            old output folders results/rqC, results/rqB, ... Kept so old numbers can be reproduced.

DRIAMS-B/C/D (data/<pair>_cross_site.npz) are the same in both versions: they have no workstation information,
so hygiene samples cannot be removed there (their resistance rates, 6-13%, suggest there are few).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = os.environ.get("AMR_VERSION", "v3")
if VERSION not in ("v2", "v3"):
    raise ValueError(f"AMR_VERSION must be v2 or v3, not {VERSION!r}")

A_DIR = ROOT / "data/processed" / ("DRIAMS-A" if VERSION == "v2" else "DRIAMS-A_v3")
XSITE_DIR = ROOT / "data"  # *_cross_site.npz with the DRIAMS-B/C/D 2018 test sets
BASELINE_DIR = ROOT / "results" / f"weis2022_{VERSION}" / "DRIAMS-A"
PARAMS_CSV = BASELINE_DIR / "frozen_params.csv"

# MLP training length. v2 used scikit-learn's 500 epochs, which on unscaled spectra means ~45+ min per tuning fold
# on a laptop. v3 uses 200 (override with AMR_MLP_MAX_ITER). Used by amr.tune, amr.rqc and amr.rqb alike.
MLP_MAX_ITER = int(os.environ.get("AMR_MLP_MAX_ITER", 500 if VERSION == "v2" else 200))


def results_dir(name):
    """results/<name> for v2 (where the old outputs are), results/v3/<name> for v3."""
    return ROOT / "results" / name if VERSION == "v2" else ROOT / "results" / VERSION / name
