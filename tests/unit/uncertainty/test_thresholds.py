from __future__ import annotations

import numpy as np
import pytest

from loan_ai.uncertainty.thresholds import (
    AUTOMATIC_DECISION,
    HUMAN_REVIEW,
    SENIOR_EXPERT_REVIEW,
    assign_confidence_tier,
    compute_confidence_tier_edges,
    discover_decision_thresholds,
    route_decision,
)


def test_compute_confidence_tier_edges_returns_n_minus_one_edges() -> None:
    confidence = np.linspace(0.5, 1.0, 1000)

    edges = compute_confidence_tier_edges(confidence, n_tiers=5)

    assert len(edges) == 4
    assert (np.diff(edges) > 0).all()  # strictly increasing


def test_assign_confidence_tier_labels_extremes_correctly() -> None:
    confidence = np.linspace(0.5, 1.0, 1000)
    edges = compute_confidence_tier_edges(confidence, n_tiers=5)

    tiers = assign_confidence_tier(np.array([0.5, 1.0]), edges)

    assert tiers[0] == "Very Low"
    assert tiers[1] == "Very High"


def test_assign_confidence_tier_wrong_label_count_raises() -> None:
    with pytest.raises(ValueError):
        assign_confidence_tier(np.array([0.5]), edges=np.array([0.6, 0.7]), labels=["A", "B"])


def test_discover_decision_thresholds_stricter_for_automatic_than_human() -> None:
    rng = np.random.RandomState(0)
    confidence = rng.uniform(0.5, 1.0, size=1000)
    # Higher confidence -> more likely correct (monotonic relationship).
    correct = (rng.uniform(0, 1, size=1000) < confidence).astype(float)

    result = discover_decision_thresholds(
        confidence, correct, auto_risk_factor=0.5, human_risk_factor=1.0
    )

    assert result["auto_threshold"] >= result["human_threshold"]
    assert result["risk_at_auto"] <= result["overall_error_rate"] + 1e-9
    assert result["risk_at_human"] <= result["overall_error_rate"] + 1e-9
    assert "justification" in result


def test_discover_decision_thresholds_perfect_model_has_zero_error() -> None:
    confidence = np.array([0.6, 0.7, 0.8, 0.9, 1.0])
    correct = np.array([1.0, 1.0, 1.0, 1.0, 1.0])

    result = discover_decision_thresholds(confidence, correct)

    assert result["overall_error_rate"] == pytest.approx(0.0)
    assert result["coverage_at_auto"] == pytest.approx(1.0)


def test_route_decision_assigns_all_three_routes() -> None:
    confidence = np.array([0.5, 0.7, 0.95])

    routes = route_decision(confidence, auto_threshold=0.9, human_threshold=0.6)

    assert routes[0] == SENIOR_EXPERT_REVIEW
    assert routes[1] == HUMAN_REVIEW
    assert routes[2] == AUTOMATIC_DECISION
