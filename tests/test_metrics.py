import numpy as np
import pandas as pd

from amr.labels import binarize
from amr.metrics import evaluate, expected_calibration_error


def test_perfect_calibration_has_zero_ece():
    y = np.array([0, 0, 1, 1])
    assert expected_calibration_error(y, y.astype(float)) == 0


def test_evaluate_keys():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(y * 0.6 + rng.random(200) * 0.4, 0, 1)
    out = evaluate(y, p)
    assert {"auroc", "auprc", "brier", "ece"} <= out.keys()
    assert out["auroc"] > 0.5


def test_binarize_merges_intermediate():
    s = pd.Series(["S", "I", "R", "-", None])
    assert binarize(s).tolist()[:3] == [0, 1, 1]
    assert binarize(s).isna().sum() == 2
