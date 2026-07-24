from __future__ import annotations

from pathlib import Path

import numpy as np

from loan_ai.uncertainty.plots import (
    generate_all_uncertainty_figures,
    plot_confidence_histogram,
    plot_probability_vs_accuracy,
    plot_risk_coverage_curve,
    plot_selective_prediction_curve,
)
from loan_ai.uncertainty.risk_analysis import compute_risk_coverage_curve
from loan_ai.uncertainty.selective_prediction import compute_selective_prediction_table


def _fake_data(seed: int = 0, n: int = 200):
    rng = np.random.RandomState(seed)
    y_proba = rng.beta(2, 2, size=n)
    y_true = (rng.uniform(0, 1, size=n) < y_proba).astype(int)
    confidence = np.maximum(y_proba, 1 - y_proba)
    y_pred = (y_proba >= 0.5).astype(int)
    correct = (y_pred == y_true).astype(int)
    return y_true, y_proba, confidence, correct


def test_plot_confidence_histogram_creates_html(tmp_path: Path) -> None:
    _, _, confidence, _ = _fake_data()

    path = plot_confidence_histogram(confidence, tmp_path)

    assert path.exists()


def test_plot_risk_coverage_curve_creates_html(tmp_path: Path) -> None:
    _, _, confidence, correct = _fake_data()
    curve = compute_risk_coverage_curve(confidence, correct, n_thresholds=20)

    path = plot_risk_coverage_curve(curve, tmp_path)

    assert path.exists()


def test_plot_selective_prediction_curve_creates_html(tmp_path: Path) -> None:
    _, _, confidence, correct = _fake_data()
    table = compute_selective_prediction_table(confidence, correct, n_thresholds=20)

    path = plot_selective_prediction_curve(table, tmp_path)

    assert path.exists()


def test_generate_all_uncertainty_figures_creates_eleven_files(tmp_path: Path) -> None:
    y_true, y_proba, confidence, correct = _fake_data()
    rng = np.random.RandomState(1)
    entropy = rng.uniform(0, 0.69, size=len(y_true))
    prediction_variance = rng.uniform(0, 0.25, size=len(y_true))
    uncertainty_score = rng.uniform(0, 1, size=len(y_true))
    curve = compute_risk_coverage_curve(confidence, correct, n_thresholds=20)
    table = compute_selective_prediction_table(confidence, correct, n_thresholds=20)

    paths = generate_all_uncertainty_figures(
        y_true=y_true,
        y_proba_positive=y_proba,
        confidence=confidence,
        entropy=entropy,
        prediction_variance=prediction_variance,
        uncertainty_score=uncertainty_score,
        correct=correct,
        risk_coverage_df=curve,
        selective_table=table,
        output_dir=tmp_path,
        n_bins=10,
    )

    assert len(paths) == 11
    assert all(p.exists() for p in paths)


def test_generate_all_uncertainty_figures_creates_twelfth_file_with_optimal_threshold(
    tmp_path: Path,
) -> None:
    y_true, y_proba, confidence, correct = _fake_data()
    rng = np.random.RandomState(1)
    entropy = rng.uniform(0, 0.69, size=len(y_true))
    prediction_variance = rng.uniform(0, 0.25, size=len(y_true))
    uncertainty_score = rng.uniform(0, 1, size=len(y_true))
    curve = compute_risk_coverage_curve(confidence, correct, n_thresholds=20)
    table = compute_selective_prediction_table(confidence, correct, n_thresholds=20)

    paths = generate_all_uncertainty_figures(
        y_true=y_true,
        y_proba_positive=y_proba,
        confidence=confidence,
        entropy=entropy,
        prediction_variance=prediction_variance,
        uncertainty_score=uncertainty_score,
        correct=correct,
        risk_coverage_df=curve,
        selective_table=table,
        output_dir=tmp_path,
        n_bins=10,
        correct_at_optimal_threshold=correct,
    )

    assert len(paths) == 12
    assert all(p.exists() for p in paths)


def test_plot_probability_vs_accuracy_creates_html(tmp_path: Path) -> None:
    _, y_proba, _, correct = _fake_data()

    path = plot_probability_vs_accuracy(y_proba, correct, tmp_path)

    assert path.exists()
