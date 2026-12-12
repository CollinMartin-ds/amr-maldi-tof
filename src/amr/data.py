"""Load the per-pair DRIAMS-A spectra.

The active data version comes from AMR_VERSION (see amr.config): v3 (default) = hospital-hygiene samples removed,
grouped by patient (data/processed/DRIAMS-A_v3, built by `python -m amr.make_v3` or notebooks 01 + 03);
v2 = the first export (data/processed/DRIAMS-A, hygiene included, grouped by case).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from amr.config import A_DIR

PAIRS = ["S_aureus_oxacillin", "E_coli_ceftriaxone", "K_pneumoniae_ceftriaxone"]


def load_pair(pair, data_dir=A_DIR):
    """Return (X, meta): X is spectra x 6000 bins; meta has year, code, group, y and fold per spectrum
    (group = patient in v3, case in v2), plus case and workstation where the file has them (v3)."""
    with np.load(Path(data_dir) / f"{pair}.npz", allow_pickle=False) as f:
        X = f["X"]
        keys = ["year", "code", "group", "y", "fold"] + [k for k in ["case", "workstation"] if k in f.files]
        meta = pd.DataFrame({k: f[k] for k in keys})
    return X, meta
