"""Binning utilities and calibration-specific error metrics (ECE, MCE, NLL).

Two distinct binning "flavors" are used throughout this package, and it is
important not to confuse them:

- **Probability-based binning** (:func:`bin_by_predicted_probability`): bins
  samples by the raw predicted probability of the positive class,
  ``P(y=1)``. This is what the classic calibration curve / reliability
  curve (Niculescu-Mizil & Caruana) plots: for each bin, does the fraction
  of actual positives match the mean predicted probability?
- **Confidence-based binning** (:func:`bin_by_confidence`): bins samples by
  the model's confidence in its *predicted* class, ``max(p, 1-p)``, and
  checks whether that predicted class was correct. This is the Guo et al.
  (2017) formulation used to define ECE/MCE, and is what a human operator
  actually experiences ("the model says it's 90% sure — how often is it
  right when it says that, regardless of which class it predicted?").
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from loan_ai.utils.exceptions import CalibrationError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


def load_base_model(path: str | Path) -> Any:
    """Load the already-fitted model to be calibrated.

    Args:
        path: Path to the joblib/pickle file.

    Returns:
        The loaded model.

    Raises:
        CalibrationError: If the file is missing or fails to load.
    """
    path = Path(path)
    if not path.is_file():
        raise CalibrationError(f"Base model file not found: {path}")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise CalibrationError(f"Failed to load base model from {path}: {exc}") from exc


def bin_by_predicted_probability(
    y_true: np.ndarray, y_proba_positive: np.ndarray, n_bins: int
) -> pd.DataFrame:
    """Bin samples by raw predicted P(y=1) — the classic calibration-curve view.

    Args:
        y_true: Ground-truth binary labels (0/1).
        y_proba_positive: Predicted probability of the positive class.
        n_bins: Number of equal-width bins over [0, 1].

    Returns:
        A DataFrame with one row per non-empty bin: ``bin_lower``,
        ``bin_upper``, ``count``, ``mean_predicted_prob`` (mean P(y=1) in
        the bin), ``fraction_of_positives`` (empirical frequency of y=1 in
        the bin — what a well-calibrated model's ``mean_predicted_prob``
        should match).
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(y_proba_positive, edges[1:-1], right=True), 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        mask = bin_idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        rows.append(
            {
                "bin_lower": edges[b],
                "bin_upper": edges[b + 1],
                "count": count,
                "mean_predicted_prob": float(y_proba_positive[mask].mean()),
                "fraction_of_positives": float(y_true[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def bin_by_confidence(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba_positive: np.ndarray, n_bins: int
) -> pd.DataFrame:
    """Bin samples by confidence in the predicted class (Guo et al. 2017 style).

    Args:
        y_true: Ground-truth binary labels (0/1).
        y_pred: Predicted binary labels (0/1).
        y_proba_positive: Predicted probability of the positive class.
        n_bins: Number of equal-width confidence bins over [0.5, 1.0]
            (confidence is always >= 0.5 for a binary argmax prediction).

    Returns:
        A DataFrame with one row per non-empty bin: ``bin_lower``,
        ``bin_upper``, ``count``, ``mean_confidence``, ``accuracy`` (fraction
        of correct predictions in the bin), ``gap`` (``accuracy - mean_confidence``).
    """
    confidence = np.maximum(y_proba_positive, 1 - y_proba_positive)
    correct = (y_pred == y_true).astype(float)

    edges = np.linspace(0.5, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        mask = bin_idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        mean_confidence = float(confidence[mask].mean())
        accuracy = float(correct[mask].mean())
        rows.append(
            {
                "bin_lower": edges[b],
                "bin_upper": edges[b + 1],
                "count": count,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
                "gap": accuracy - mean_confidence,
            }
        )
    return pd.DataFrame(rows)


def compute_ece(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba_positive: np.ndarray, n_bins: int
) -> float:
    """Compute the Expected Calibration Error.

    ECE is the weighted average, across confidence bins, of the absolute
    gap between accuracy and confidence: ``sum_b (n_b / N) * |acc_b - conf_b|``.
    A perfectly calibrated model (confidence always matches true accuracy)
    has ECE = 0. It is the single most-cited scalar summary of calibration
    quality, but it can hide large errors in individual bins — see
    :func:`compute_mce` for the complementary worst-case view.

    Args:
        y_true: Ground-truth binary labels (0/1).
        y_pred: Predicted binary labels (0/1).
        y_proba_positive: Predicted probability of the positive class.
        n_bins: Number of confidence bins.

    Returns:
        ECE in [0, 1] (lower is better).
    """
    stats = bin_by_confidence(y_true, y_pred, y_proba_positive, n_bins)
    total = stats["count"].sum()
    weights = stats["count"] / total
    return float((weights * stats["gap"].abs()).sum())


def compute_mce(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba_positive: np.ndarray, n_bins: int
) -> float:
    """Compute the Maximum Calibration Error.

    MCE is the largest per-bin |accuracy - confidence| gap, i.e. the
    worst-case miscalibration across confidence levels rather than the
    (count-weighted) average — important for high-stakes decisions where
    even one badly-miscalibrated confidence region (e.g. "always 95% sure
    but only right 60% of the time in that range") is unacceptable, even if
    it covers few samples and barely moves the overall ECE.

    Args:
        y_true: Ground-truth binary labels (0/1).
        y_pred: Predicted binary labels (0/1).
        y_proba_positive: Predicted probability of the positive class.
        n_bins: Number of confidence bins.

    Returns:
        MCE in [0, 1] (lower is better). 0.0 if there are no samples.
    """
    stats = bin_by_confidence(y_true, y_pred, y_proba_positive, n_bins)
    if stats.empty:
        return 0.0
    return float(stats["gap"].abs().max())


def compute_nll(y_true: np.ndarray, y_proba_positive: np.ndarray, eps: float = 1e-15) -> float:
    """Compute the total Negative Log Likelihood (sum, not mean).

    Deliberately reported as a *sum* over all samples, not a mean — this is
    what distinguishes it from ``log_loss`` (the mean per-sample negative
    log likelihood, already computed in
    ``loan_ai.evaluation.metrics.compute_classification_metrics``). Both
    measure the same underlying quantity (how well the predicted
    probabilities explain the observed labels), but NLL as a sum scales
    with dataset size and is the quantity that a maximum-likelihood
    estimation procedure would actually minimize — useful when comparing
    total explanatory power rather than a per-sample average.

    Args:
        y_true: Ground-truth binary labels (0/1).
        y_proba_positive: Predicted probability of the positive class.
        eps: Clipping bound to avoid ``log(0)``.

    Returns:
        The total negative log likelihood (>= 0, lower is better).
    """
    p = np.clip(y_proba_positive, eps, 1 - eps)
    return float(-np.sum(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def analyze_probability_distribution(y_proba_positive: np.ndarray) -> dict[str, float]:
    """Summarize the distribution of predicted probabilities.

    Used on the raw (pre-calibration) validation-set probabilities as a
    diagnostic: Random Forest probabilities are known to be compressed
    away from 0/1 (Niculescu-Mizil & Caruana, 2005) due to averaging over
    many trees, which this summary makes directly visible.

    Args:
        y_proba_positive: Predicted probability of the positive class.

    Returns:
        Dict with min, max, mean, std, median, the 5th/25th/75th/95th
        percentiles, and the fraction of predictions that are confidently
        low (<0.05), confidently high (>0.95), or near-boundary (0.4-0.6).
    """
    p = np.asarray(y_proba_positive, dtype=float)
    return {
        "min": float(p.min()),
        "max": float(p.max()),
        "mean": float(p.mean()),
        "std": float(p.std()),
        "median": float(np.median(p)),
        "p05": float(np.percentile(p, 5)),
        "p25": float(np.percentile(p, 25)),
        "p75": float(np.percentile(p, 75)),
        "p95": float(np.percentile(p, 95)),
        "fraction_confidently_low": float((p < 0.05).mean()),
        "fraction_confidently_high": float((p > 0.95).mean()),
        "fraction_near_boundary": float(((p >= 0.4) & (p <= 0.6)).mean()),
    }
