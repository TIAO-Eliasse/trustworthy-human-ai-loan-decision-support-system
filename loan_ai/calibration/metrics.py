"""Full calibration metric suite.

Reuses ``loan_ai.evaluation.metrics.compute_classification_metrics`` (Module
2) for the discrimination/classification metrics — never reimplemented here
— and adds the three calibration-specific metrics (ECE, MCE, NLL) from
``calibration.utils``.

Meaning of every metric (Step 4):

- **accuracy**: fraction of predictions matching the true label. Measures
  discrimination at the default 0.5 threshold, not calibration.
- **precision**: of predicted "Rejected", the fraction actually Rejected.
- **recall**: of actual "Rejected", the fraction correctly predicted.
- **f1_score**: harmonic mean of precision and recall.
- **balanced_accuracy**: mean of recall computed per class, robust to the
  ~62/38 class imbalance.
- **roc_auc**: probability a random positive is ranked above a random
  negative — measures ranking quality, entirely threshold- and
  scale-independent, and *unaffected in principle* by monotonic
  calibration transforms (Platt/isotonic are monotonic).
- **pr_auc**: area under the precision-recall curve, more informative than
  ROC-AUC under class imbalance.
- **log_loss**: mean per-sample negative log likelihood
  ``-mean(y*log(p) + (1-y)*log(1-p))``. Penalizes confident wrong
  predictions heavily; sensitive to both discrimination and calibration.
- **brier_score**: mean squared error between predicted probability and
  the true 0/1 label. A "proper scoring rule": uniquely minimized when
  predicted probabilities equal the true underlying probabilities, making
  it a direct, single-number calibration+discrimination quality measure.
- **mcc**: Matthews Correlation Coefficient, a balanced measure of binary
  classification quality even under class imbalance.
- **ece** (Expected Calibration Error): count-weighted average gap between
  confidence and accuracy across bins — the headline calibration-quality
  number. 0 = perfectly calibrated.
- **mce** (Maximum Calibration Error): the single worst-bin gap — exposes
  localized miscalibration that ECE's averaging can hide.
- **nll** (Negative Log Likelihood, *summed* not averaged): total
  likelihood-based cost across the dataset; scales with sample size,
  unlike log_loss's per-sample average.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from loan_ai.calibration.utils import compute_ece, compute_mce, compute_nll
from loan_ai.evaluation.metrics import compute_classification_metrics
from loan_ai.utils.exceptions import CalibrationError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


def compute_calibration_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray, n_bins: int
) -> dict[str, Any]:
    """Compute the full metric suite for one model's predictions.

    Args:
        y_true: Ground-truth binary labels (0/1).
        y_pred: Predicted binary labels (0/1).
        y_proba: Predicted probabilities, shape ``(n_samples,)`` or
            ``(n_samples, 2)``.
        n_bins: Number of bins used for ECE/MCE.

    Returns:
        Dict with all classification metrics (accuracy, precision, recall,
        specificity, f1_score, balanced_accuracy, roc_auc, pr_auc, mcc,
        log_loss, brier_score) plus ``ece``, ``mce``, ``nll``.

    Raises:
        CalibrationError: If metrics cannot be computed.
    """
    y_proba_positive = y_proba[:, 1] if np.ndim(y_proba) == 2 else np.asarray(y_proba)

    try:
        metrics = compute_classification_metrics(y_true, y_pred, y_proba)
    except Exception as exc:
        raise CalibrationError(f"Failed to compute classification metrics: {exc}") from exc

    metrics["ece"] = compute_ece(y_true, y_pred, y_proba_positive, n_bins)
    metrics["mce"] = compute_mce(y_true, y_pred, y_proba_positive, n_bins)
    metrics["nll"] = compute_nll(y_true, y_proba_positive)
    return metrics
