"""Label handling for AST phenotypes."""
import numpy as np
import pandas as pd

LABEL_MAP = {"S": 0, "I": 1, "R": 1}  # intermediate merged into resistant


def binarize(phenotypes: pd.Series) -> pd.Series:
    """Map S/I/R strings to 0/1; anything else (missing, '-', etc.) becomes NaN."""
    return phenotypes.astype("string").str.strip().str.upper().map(LABEL_MAP).astype(float)


def drop_unlabelled(X: np.ndarray, y: pd.Series, *others):
    """Keep rows with a valid binary label."""
    mask = y.notna().to_numpy()
    return (X[mask], y[mask].astype(int).to_numpy(), *(o[mask] for o in others))
