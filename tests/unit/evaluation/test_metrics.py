from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from loan_ai.evaluation.metrics import (
    compute_classification_metrics,
    compute_confidence_interval,
    compute_specificity,
    repeated_stratified_cv,
)
from loan_ai.utils.exceptions import ModelEvaluationError


def test_compute_specificity_perfect_negatives() -> None:
    y_true = np.array([0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 0])  # all negatives correctly predicted

    assert compute_specificity(y_true, y_pred) == 1.0


def test_compute_specificity_no_negatives_returns_zero() -> None:
    y_true = np.array([1, 1, 1])
    y_pred = np.array([1, 1, 0])

    assert compute_specificity(y_true, y_pred) == 0.0


def test_compute_classification_metrics_perfect_predictions() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    y_proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]])

    metrics = compute_classification_metrics(y_true, y_pred, y_proba)

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["specificity"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["mcc"] == 1.0
    assert metrics["brier_score"] < 0.1


def test_compute_classification_metrics_accepts_1d_proba() -> None:
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0])
    y_proba_1d = np.array([0.1, 0.9, 0.2, 0.4])

    metrics = compute_classification_metrics(y_true, y_pred, y_proba_1d)

    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_compute_classification_metrics_single_class_raises() -> None:
    y_true = np.array([0, 0, 0])
    y_pred = np.array([0, 0, 0])
    y_proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3]])

    with pytest.raises(ModelEvaluationError):
        compute_classification_metrics(y_true, y_pred, y_proba)


def test_compute_confidence_interval_single_value() -> None:
    lower, upper = compute_confidence_interval(np.array([0.8]))

    assert lower == upper == 0.8


def test_compute_confidence_interval_brackets_the_mean() -> None:
    values = np.array([0.80, 0.82, 0.79, 0.85, 0.81, 0.83, 0.78, 0.84])

    lower, upper = compute_confidence_interval(values)

    assert lower < values.mean() < upper


def test_repeated_stratified_cv_returns_expected_structure() -> None:
    X, y = make_classification(
        n_samples=200, n_features=8, weights=[0.65, 0.35], random_state=0
    )
    model = RandomForestClassifier(n_estimators=20, random_state=0, n_jobs=-1)

    summary = repeated_stratified_cv(model, X, y, n_splits=3, n_repeats=2, seed=0)

    assert set(summary.keys()) == {
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc",
        "mcc",
        "log_loss",
        "brier_score",
    }
    for metric_summary in summary.values():
        assert metric_summary["n_folds"] == 6  # 3 splits x 2 repeats
        assert len(metric_summary["values"]) == 6
        assert (
            metric_summary["ci_95_lower"] <= metric_summary["mean"] <= metric_summary["ci_95_upper"]
        )

    # log_loss and brier_score must be reported on their natural positive scale.
    assert summary["log_loss"]["mean"] > 0
    assert summary["brier_score"]["mean"] > 0
