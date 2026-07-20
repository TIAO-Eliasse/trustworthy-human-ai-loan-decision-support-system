from __future__ import annotations

import numpy as np
import pytest

from loan_ai.calibration.metrics import compute_calibration_metrics
from loan_ai.utils.exceptions import CalibrationError


def test_compute_calibration_metrics_includes_all_expected_keys() -> None:
    y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    y_pred = np.array([0, 0, 1, 1, 0, 1, 0, 0])
    y_proba = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.2])

    metrics = compute_calibration_metrics(y_true, y_pred, y_proba, n_bins=5)

    expected_keys = {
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
        "ece",
        "mce",
        "nll",
    }
    assert expected_keys <= set(metrics.keys())


def test_compute_calibration_metrics_perfect_predictions_zero_calibration_error() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    y_proba = np.array([0.0, 0.0, 1.0, 1.0])

    metrics = compute_calibration_metrics(y_true, y_pred, y_proba, n_bins=5)

    assert metrics["accuracy"] == 1.0
    assert metrics["ece"] == pytest.approx(0.0)
    assert metrics["mce"] == pytest.approx(0.0)


def test_compute_calibration_metrics_single_class_raises() -> None:
    y_true = np.array([0, 0, 0])
    y_pred = np.array([0, 0, 0])
    y_proba = np.array([0.1, 0.2, 0.3])

    with pytest.raises(CalibrationError):
        compute_calibration_metrics(y_true, y_pred, y_proba, n_bins=5)
