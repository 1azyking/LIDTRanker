"""Evaluation metrics (same definitions as 2609/multisplit_ablation/metrics.py).

PAcc: accuracy over all pairs of test materials, excluding pairs whose relative
LDT difference is at most 5% (the tie rule of pairData_5). SPC: Spearman
correlation between prediction and LDT. R2 only for regressors.
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

TIE_RELATIVE_DIFF = 0.05


def pairwise_true_labels(y_true: np.ndarray, tie_rel: float = TIE_RELATIVE_DIFF) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=float)
    true_diff = y_true[:, None] - y_true[None, :]
    min_val = np.minimum(y_true[:, None], y_true[None, :])
    relative_diff = np.abs(true_diff) / (min_val + 1e-8)

    labels = np.zeros_like(true_diff)
    ordered = relative_diff > tie_rel
    labels[ordered] = np.sign(true_diff[ordered])
    return labels


def pairwise_accuracy(y_pred: np.ndarray, y_true: np.ndarray, tie_rel: float = TIE_RELATIVE_DIFF) -> float:
    y_pred = np.asarray(y_pred, dtype=float)
    pred_labels = np.sign(y_pred[:, None] - y_pred[None, :])
    true_labels = pairwise_true_labels(y_true, tie_rel)

    valid = true_labels != 0
    n_valid = int(valid.sum())
    if n_valid == 0:
        return float("nan")
    n_correct = int((pred_labels[valid] == true_labels[valid]).sum())
    return n_correct / n_valid


def spearman(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    return float(spearmanr(y_pred, y_true).statistic)


def ranking_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> dict:
    return {
        "pacc": pairwise_accuracy(y_pred, y_true),
        "spc": spearman(y_pred, y_true),
        "r2": float("nan"),
    }


def regression_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> dict:
    result = ranking_metrics(y_pred, y_true)
    result["r2"] = float(r2_score(y_true, y_pred))
    return result
