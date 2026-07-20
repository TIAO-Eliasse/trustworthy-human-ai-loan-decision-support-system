from __future__ import annotations

import numpy as np
import pytest

from loan_ai.uncertainty.selective_prediction import (
    compute_selective_prediction_table,
    evaluate_at_threshold,
)


def test_compute_selective_prediction_table_has_expected_columns() -> None:
    confidence = np.linspace(0.5, 1.0, 50)
    correct = np.ones(50)

    table = compute_selective_prediction_table(confidence, correct, n_thresholds=10)

    expected_columns = {"threshold", "coverage", "risk", "selective_accuracy", "selective_error"}
    assert expected_columns <= set(table.columns)


def test_selective_accuracy_and_error_are_complementary() -> None:
    confidence = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0] * 10)
    correct = np.array([1, 0, 1, 0, 1, 1] * 10, dtype=float)

    table = compute_selective_prediction_table(confidence, correct, n_thresholds=10)

    valid = table.dropna(subset=["selective_accuracy"])
    assert (valid["selective_accuracy"] + valid["selective_error"]).apply(
        lambda v: v == pytest.approx(1.0)
    ).all()


def test_evaluate_at_threshold_matches_manual_computation() -> None:
    confidence = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
    correct = np.array([0, 1, 1, 1, 1], dtype=float)

    result = evaluate_at_threshold(confidence, correct, threshold=0.7)

    # Retained: 0.7, 0.8, 0.9 -> all correct.
    assert result["n_retained"] == 3
    assert result["coverage"] == pytest.approx(3 / 5)
    assert result["risk"] == pytest.approx(0.0)
    assert result["selective_accuracy"] == pytest.approx(1.0)


def test_evaluate_at_threshold_no_samples_retained() -> None:
    confidence = np.array([0.1, 0.2])
    correct = np.array([1.0, 1.0])

    result = evaluate_at_threshold(confidence, correct, threshold=0.99)

    assert result["n_retained"] == 0
    assert np.isnan(result["risk"])
