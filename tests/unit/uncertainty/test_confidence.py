from __future__ import annotations

import numpy as np
import pytest

from loan_ai.uncertainty.confidence import compute_confidence, compute_margin_confidence


def test_compute_confidence_is_max_of_p_and_complement() -> None:
    proba = np.array([0.1, 0.5, 0.9])

    confidence = compute_confidence(proba)

    assert confidence.tolist() == pytest.approx([0.9, 0.5, 0.9])


def test_compute_confidence_bounded_between_half_and_one() -> None:
    proba = np.linspace(0, 1, 101)

    confidence = compute_confidence(proba)

    assert (confidence >= 0.5).all()
    assert (confidence <= 1.0).all()


def test_compute_margin_confidence_matches_formula() -> None:
    proba = np.array([0.1, 0.5, 0.9, 1.0])

    margin = compute_margin_confidence(proba)

    assert margin.tolist() == pytest.approx([0.8, 0.0, 0.8, 1.0])


def test_margin_confidence_is_zero_at_maximal_uncertainty() -> None:
    margin = compute_margin_confidence(np.array([0.5]))

    assert margin[0] == pytest.approx(0.0)
