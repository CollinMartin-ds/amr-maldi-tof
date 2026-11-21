"""Leakage-free splits: always grouped by patient/isolate code."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def group_split(y, groups, test_size=0.2, seed=42):
    """Stratified train/test split where no group appears on both sides.

    Returns (train_idx, test_idx).
    """
    n_splits = max(2, round(1 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(np.zeros(len(y)), y, groups))
    return train_idx, test_idx


def temporal_split(years, train_years, test_years):
    """Train on early years, test on later ones (research question c)."""
    years = np.asarray(years)
    return np.where(np.isin(years, train_years))[0], np.where(np.isin(years, test_years))[0]


def save_split(path, ids, train_idx, test_idx):
    """Version a split on disk as a CSV of sample id -> fold."""
    ids = np.asarray(ids)
    df = pd.concat([
        pd.DataFrame({"id": ids[train_idx], "fold": "train"}),
        pd.DataFrame({"id": ids[test_idx], "fold": "test"}),
    ])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
