from __future__ import annotations

from pathlib import Path

import numpy as np

from loan_ai.calibration.plots import (
    generate_all_calibration_figures,
    plot_calibration_curve,
    plot_confidence_vs_accuracy,
    plot_reliability_diagram,
)


def _fake_predictions(seed: int = 0) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.RandomState(seed)
    n = 200
    y_proba = rng.beta(2, 2, size=n)
    y_pred = (y_proba >= 0.5).astype(int)
    return {
        "Original (uncalibrated)": {"y_pred": y_pred, "y_proba_positive": y_proba},
        "Platt Scaling (Sigmoid)": {
            "y_pred": y_pred,
            "y_proba_positive": np.clip(y_proba * 0.9 + 0.05, 0, 1),
        },
    }


def test_plot_calibration_curve_creates_html(tmp_path: Path) -> None:
    rng = np.random.RandomState(0)
    y_true = rng.randint(0, 2, size=200)
    predictions = _fake_predictions()

    path = plot_calibration_curve(y_true, predictions, tmp_path, n_bins=10)

    assert path.exists()


def test_plot_reliability_diagram_creates_html(tmp_path: Path) -> None:
    rng = np.random.RandomState(0)
    y_true = rng.randint(0, 2, size=200)
    predictions = _fake_predictions()

    path = plot_reliability_diagram(y_true, predictions, tmp_path, n_bins=10)

    assert path.exists()


def test_plot_confidence_vs_accuracy_creates_html(tmp_path: Path) -> None:
    rng = np.random.RandomState(0)
    y_true = rng.randint(0, 2, size=200)
    predictions = _fake_predictions()

    path = plot_confidence_vs_accuracy(y_true, predictions, tmp_path, n_bins=10)

    assert path.exists()


def test_generate_all_calibration_figures_creates_seven_files(tmp_path: Path) -> None:
    rng = np.random.RandomState(0)
    y_true = rng.randint(0, 2, size=200)
    predictions = _fake_predictions()

    paths = generate_all_calibration_figures(
        y_true,
        predictions,
        original_name="Original (uncalibrated)",
        best_name="Platt Scaling (Sigmoid)",
        output_dir=tmp_path,
        n_bins=10,
    )

    assert len(paths) == 7
    assert all(p.exists() for p in paths)
