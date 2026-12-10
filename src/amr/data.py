"""Load the per-pair spectra exported by notebooks/03_export_pairs_colab."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
PAIRS = ["S_aureus_oxacillin", "E_coli_ceftriaxone", "K_pneumoniae_ceftriaxone"]


def load_pair(pair, site="A", data_dir=DATA_DIR):
    """Return (X, meta): X is spectra x 6000 bins, meta has year, code, group, y and fold per spectrum."""
    with np.load(Path(data_dir) / f"DRIAMS-{site}" / f"{pair}.npz", allow_pickle=False) as f:
        X = f["X"]
        meta = pd.DataFrame({k: f[k] for k in ["year", "code", "group", "y", "fold"]})
    return X, meta
