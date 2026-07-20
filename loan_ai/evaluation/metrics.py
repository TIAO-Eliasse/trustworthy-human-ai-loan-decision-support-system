"""Classification metrics and robust repeated cross-validation.

Two distinct evaluation needs are covered here:
  - :func:`compute_classification_metrics`: a full metric suite computed
    once on a given (predictions, probabilities) pair — used for
    train/validation/test point-estimates.
  - :func:`repeated_stratified_cv`: the same metrics computed across
    Repeated Stratified K-Fold splits, summarized as mean / std / 95% CI —
    used once, on the final tuned model, to report a robust performance
    estimate rather than a single lucky/unlucky number.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats as scipy_stats
from sklearn.base import ClassifierMixin
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    make_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from loan_ai.utils.exceptions import ModelEvaluationError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)

# Metrics that cross_validate computes on a "higher is better, but internally
# negated" scale (sklearn convention for loss-like scores) and must be
# flipped back to their natural positive scale before reporting.
_NEGATED_METRICS = {"log_loss", "brier_score"}


def compute_specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute specificity (true negative rate): TN / (TN + FP).

    Not built into sklearn as a named function, unlike recall (sensitivity),
    despite being equally standard in binary classification evaluation.

    Args:
        y_true: Ground-truth binary labels (0/1).
        y_pred: Predicted binary labels (0/1).

    Returns:
        Specificity in [0, 1]. Returns 0.0 if there are no negative samples.
    """
    tn, fp, _fn, _tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
) -> dict[str, float]:
    """Compute the full classification metric suite for one set of predictions.

    Args:
        y_true: Ground-truth binary labels (0/1).
        y_pred: Predicted binary labels (0/1), at the model's chosen threshold.
        y_proba: Predicted probabilities — either shape ``(n_samples,)``
            (positive-class probability) or ``(n_samples, 2)`` (as returned
            by ``predict_proba``).

    Returns:
        Dict with keys: accuracy, precision, recall, specificity, f1_score,
        balanced_accuracy, roc_auc, pr_auc, mcc, log_loss, brier_score.

    Raises:
        ModelEvaluationError: If metrics cannot be computed (e.g. ``y_true``
            contains only one class, making ROC-AUC undefined).
    """
    if len(np.unique(y_true)) < 2:
        raise ModelEvaluationError(
            "Cannot compute classification metrics: y_true contains only one class "
            "(ROC-AUC, PR-AUC, and MCC are undefined in that case)."
        )

    y_proba_positive = y_proba[:, 1] if np.ndim(y_proba) == 2 else np.asarray(y_proba)

    try:
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "specificity": compute_specificity(y_true, y_pred),
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "roc_auc": float(roc_auc_score(y_true, y_proba_positive)),
            "pr_auc": float(average_precision_score(y_true, y_proba_positive)),
            "mcc": float(matthews_corrcoef(y_true, y_pred)),
            "log_loss": float(log_loss(y_true, y_proba_positive, labels=[0, 1])),
            "brier_score": float(brier_score_loss(y_true, y_proba_positive)),
        }
    except ValueError as exc:
        raise ModelEvaluationError(f"Failed to compute classification metrics: {exc}") from exc


def compute_confidence_interval(
    values: np.ndarray, confidence: float = 0.95
) -> tuple[float, float]:
    """Compute a confidence interval for the mean of a small sample.

    Uses the t-distribution (not a flat 1.96 z-score) since repeated CV
    typically yields a modest number of fold estimates (e.g. 50), where the
    t-distribution's fatter tails give a more honest interval than the
    large-sample normal approximation.

    Args:
        values: 1D array of per-fold metric values.
        confidence: Confidence level (default 0.95 for a 95% CI).

    Returns:
        A ``(lower, upper)`` tuple. If fewer than 2 values are given, both
        bounds equal the mean (no variance can be estimated).
    """
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, mean

    sem = scipy_stats.sem(values)
    margin = sem * scipy_stats.t.ppf((1 + confidence) / 2, df=len(values) - 1)
    return float(mean - margin), float(mean + margin)


def _build_scorers() -> dict[str, Any]:
    """Build the scorer dict shared by every repeated-CV run."""
    return {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "specificity": make_scorer(compute_specificity),
        "f1_score": "f1",
        "balanced_accuracy": "balanced_accuracy",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "mcc": make_scorer(matthews_corrcoef),
        "log_loss": "neg_log_loss",
        "brier_score": "neg_brier_score",
    }


def repeated_stratified_cv(
    model: ClassifierMixin,
    X: Any,
    y: Any,
    n_splits: int,
    n_repeats: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Evaluate a model via Repeated Stratified K-Fold CV, with mean/std/95% CI.

    Stratification preserves the Approved/Rejected class ratio in every
    fold; repetition with different fold assignments estimates the
    *variance* of the performance estimate itself, not just its mean — this
    is what turns a single CV score into a genuine confidence interval.

    Args:
        model: An unfitted, configured classifier (typically the best
            model found by hyperparameter search).
        X: Full training feature matrix.
        y: Full training target vector.
        n_splits: Number of folds per repeat (e.g. 10).
        n_repeats: Number of repeats with different fold assignments (e.g. 5).
        seed: Random seed for fold assignment reproducibility.

    Returns:
        Dict keyed by metric name, each value a dict with ``mean``, ``std``,
        ``ci_95_lower``, ``ci_95_upper``, ``n_folds``, and ``values`` (the
        raw per-fold scores, e.g. for plotting a score-distribution figure).

    Raises:
        ModelEvaluationError: If cross-validation fails to run.
    """
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    scorers = _build_scorers()

    logger.info(
        "Running Repeated Stratified K-Fold CV: n_splits=%d, n_repeats=%d (%d total fits)",
        n_splits,
        n_repeats,
        n_splits * n_repeats,
    )
    try:
        cv_results = cross_validate(model, X, y, cv=cv, scoring=scorers, n_jobs=-1)
    except ValueError as exc:
        raise ModelEvaluationError(f"Repeated stratified CV failed: {exc}") from exc

    summary: dict[str, dict[str, Any]] = {}
    for metric_name in scorers:
        values = np.asarray(cv_results[f"test_{metric_name}"], dtype=float)
        if metric_name in _NEGATED_METRICS:
            values = -values

        ci_lower, ci_upper = compute_confidence_interval(values)
        summary[metric_name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "ci_95_lower": ci_lower,
            "ci_95_upper": ci_upper,
            "n_folds": len(values),
            "values": values.tolist(),
        }

    logger.info(
        "Repeated CV complete. ROC-AUC: %.4f +/- %.4f (95%% CI [%.4f, %.4f])",
        summary["roc_auc"]["mean"],
        summary["roc_auc"]["std"],
        summary["roc_auc"]["ci_95_lower"],
        summary["roc_auc"]["ci_95_upper"],
    )
    return summary
