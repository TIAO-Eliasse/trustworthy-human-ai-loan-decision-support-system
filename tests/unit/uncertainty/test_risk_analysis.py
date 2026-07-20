from __future__ import annotations

import numpy as np
import pytest

from loan_ai.uncertainty.risk_analysis import compute_aurc, compute_risk_coverage_curve


def test_risk_coverage_curve_columns_and_length() -> None:
    confidence = np.linspace(0.5, 1.0, 50)
    correct = np.ones(50)

    curve = compute_risk_coverage_curve(confidence, correct, n_thresholds=20)

    assert set(curve.columns) == {"threshold", "coverage", "risk"}
    assert len(curve) == 20


def test_risk_coverage_curve_zero_risk_for_perfect_model() -> None:
    confidence = np.linspace(0.5, 1.0, 50)
    correct = np.ones(50)

    curve = compute_risk_coverage_curve(confidence, correct, n_thresholds=20)

    assert (curve["risk"] == 0).all()


def test_risk_decreases_as_threshold_increases_when_confidence_is_informative() -> None:
    rng = np.random.RandomState(0)
    confidence = rng.uniform(0.5, 1.0, size=2000)
    correct = (rng.uniform(0, 1, size=2000) < confidence).astype(float)

    curve = compute_risk_coverage_curve(confidence, correct, n_thresholds=20)

    # Risk at the highest threshold should be no worse than risk at the lowest.
    assert curve["risk"].iloc[-1] <= curve["risk"].iloc[0] + 0.05


def test_compute_aurc_zero_for_perfect_model() -> None:
    confidence = np.linspace(0.5, 1.0, 50)
    correct = np.ones(50)
    curve = compute_risk_coverage_curve(confidence, correct, n_thresholds=20)

    aurc = compute_aurc(curve)

    assert aurc == pytest.approx(0.0)


def test_compute_aurc_handles_all_nan_gracefully() -> None:
    import pandas as pd

    curve = pd.DataFrame({"threshold": [0.5], "coverage": [1.0], "risk": [float("nan")]})

    assert np.isnan(compute_aurc(curve))
