"""Evaluation metrics: discrimination, operating point and calibration."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - y_prob[m].mean())
    return ece


def sensitivity_at_specificity(y_true, y_prob, specificity=0.9):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ok = (1 - fpr) >= specificity
    return float(tpr[ok].max()) if ok.any() else 0.0


def evaluate(y_true, y_prob, specificity=0.9):
    return {
        "auroc": roc_auc_score(y_true, y_prob),
        "auprc": average_precision_score(y_true, y_prob),
        "prevalence": float(np.mean(y_true)),
        f"sens@spec{specificity:.2f}": sensitivity_at_specificity(y_true, y_prob, specificity),
        "brier": brier_score_loss(y_true, y_prob),
        "ece": expected_calibration_error(y_true, y_prob),
    }


def bootstrap_ci(y_true, y_prob, metric, n_boot=1000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for a metric(y_true, y_prob) on the test set."""
    rng = np.random.default_rng(seed)
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    stats = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[i])) < 2:
            continue
        stats.append(metric(y_true[i], y_prob[i]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(np.mean(stats)), float(lo), float(hi)
