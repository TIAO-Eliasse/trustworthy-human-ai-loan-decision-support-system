from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest

from loan_ai.calibration.utils import (
    analyze_probability_distribution,
    bin_by_confidence,
    bin_by_predicted_probability,
    compute_ece,
    compute_mce,
    compute_nll,
    load_base_model,
)
from loan_ai.utils.exceptions import CalibrationError


def test_bin_by_predicted_probability_perfect_calibration() -> None:
    # 100 samples, predicted prob 0.2 for half, 0.8 for the other half,
    # with exactly 20% / 80% of each group being positive -> perfectly calibrated.
    y_true = np.array([0] * 40 + [1] * 10 + [0] * 10 + [1] * 40)
    y_proba = np.array([0.2] * 50 + [0.8] * 50)

    stats = bin_by_predicted_probability(y_true, y_proba, n_bins=10)

    low_bin = stats[stats["mean_predicted_prob"] < 0.5].iloc[0]
    high_bin = stats[stats["mean_predicted_prob"] >= 0.5].iloc[0]
    assert low_bin["fraction_of_positives"] == pytest.approx(0.2)
    assert high_bin["fraction_of_positives"] == pytest.approx(0.8)


def test_bin_by_confidence_computes_gap() -> None:
    y_true = np.array([1, 1, 1, 1, 0])
    y_pred = np.array([1, 1, 1, 1, 1])  # last one wrong
    y_proba = np.array([0.9, 0.9, 0.9, 0.9, 0.9])  # all confidently predict class 1

    stats = bin_by_confidence(y_true, y_pred, y_proba, n_bins=10)

    assert len(stats) == 1  # all samples fall in the same confidence bin
    row = stats.iloc[0]
    assert row["mean_confidence"] == pytest.approx(0.9)
    assert row["accuracy"] == pytest.approx(0.8)  # 4/5 correct
    assert row["gap"] == pytest.approx(0.8 - 0.9)


def test_compute_ece_zero_for_perfect_calibration() -> None:
    y_true = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    y_proba = np.array([1.0] * 5 + [0.0] * 5)

    ece = compute_ece(y_true, y_pred, y_proba, n_bins=10)

    assert ece == pytest.approx(0.0)


def test_compute_ece_positive_for_miscalibrated_model() -> None:
    y_true = np.array([1, 0, 1, 0, 1, 0])
    y_pred = np.array([1, 1, 1, 1, 1, 1])
    y_proba = np.array([0.95, 0.95, 0.95, 0.95, 0.95, 0.95])  # overconfident, only 50% correct

    ece = compute_ece(y_true, y_pred, y_proba, n_bins=10)

    assert ece > 0.3


def test_compute_mce_is_worst_bin_not_average() -> None:
    # Two bins: one perfectly calibrated (gap=0), one badly miscalibrated (gap large).
    y_true = np.array([1, 1, 1, 1] + [1, 0, 0, 0])
    y_pred = np.array([1, 1, 1, 1] + [1, 1, 1, 1])
    y_proba = np.array([0.95, 0.95, 0.95, 0.95] + [0.55, 0.55, 0.55, 0.55])

    ece = compute_ece(y_true, y_pred, y_proba, n_bins=10)
    mce = compute_mce(y_true, y_pred, y_proba, n_bins=10)

    assert mce >= ece  # MCE (worst case) can never be below the weighted average


def test_compute_mce_empty_input_returns_zero() -> None:
    assert compute_mce(np.array([]), np.array([]), np.array([]), n_bins=10) == 0.0


def test_compute_nll_matches_manual_calculation() -> None:
    y_true = np.array([1, 0])
    y_proba = np.array([0.8, 0.3])

    nll = compute_nll(y_true, y_proba)

    expected = -(np.log(0.8) + np.log(0.7))
    assert nll == pytest.approx(expected)


def test_compute_nll_is_sum_not_mean_scales_with_n() -> None:
    y_true = np.array([1, 1])
    y_proba = np.array([0.9, 0.9])

    nll_two = compute_nll(y_true, y_proba)
    nll_four = compute_nll(np.array([1, 1, 1, 1]), np.array([0.9, 0.9, 0.9, 0.9]))

    assert nll_four == pytest.approx(2 * nll_two)


def test_analyze_probability_distribution_summary_stats() -> None:
    p = np.array([0.01, 0.02, 0.5, 0.98, 0.99])

    stats = analyze_probability_distribution(p)

    assert stats["min"] == pytest.approx(0.01)
    assert stats["max"] == pytest.approx(0.99)
    assert stats["fraction_confidently_low"] == pytest.approx(2 / 5)
    assert stats["fraction_confidently_high"] == pytest.approx(2 / 5)
    assert stats["fraction_near_boundary"] == pytest.approx(1 / 5)


def test_load_base_model_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(CalibrationError):
        load_base_model(tmp_path / "does_not_exist.pkl")


def test_load_base_model_success(tmp_path: Path) -> None:
    path = tmp_path / "model.pkl"
    joblib.dump({"fake": "model"}, path)

    loaded = load_base_model(path)

    assert loaded == {"fake": "model"}
