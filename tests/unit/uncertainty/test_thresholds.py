from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from loan_ai.uncertainty.thresholds import (
    AUTOMATIC_DECISION,
    HUMAN_REVIEW,
    SENIOR_EXPERT_REVIEW,
    assign_confidence_tier,
    compute_confidence_tier_edges,
    discover_decision_thresholds,
    find_optimal_threshold,
    find_uncertain_probability_band,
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


def test_find_optimal_threshold_prefers_low_threshold_when_false_approval_is_expensive() -> None:
    # 4 applicants who should be Rejected (y=1) sit at p=0.3 -- just under 0.5.
    # A naive 0.5 threshold approves them (false approval); with false approval
    # costing 5x a false rejection, the optimal threshold should drop below 0.3
    # to correctly reject them instead.
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y_proba = np.array([0.3, 0.3, 0.3, 0.3, 0.1, 0.1, 0.1, 0.1])

    result = find_optimal_threshold(
        y_true, y_proba, cost_false_approval=5.0, cost_false_rejection=1.0
    )

    assert result["optimal_threshold"] <= 0.3
    assert result["optimal_total_cost"] < result["naive_total_cost"]
    assert result["naive_threshold"] == 0.5


def test_find_optimal_threshold_matches_naive_when_costs_are_symmetric() -> None:
    rng = np.random.RandomState(0)
    y_proba = rng.uniform(0, 1, size=500)
    y_true = (rng.uniform(0, 1, size=500) < y_proba).astype(int)

    result = find_optimal_threshold(
        y_true, y_proba, cost_false_approval=1.0, cost_false_rejection=1.0
    )

    # With symmetric costs, minimizing cost is equivalent to minimizing error
    # rate -- the optimal threshold should not do worse than the naive one.
    assert result["optimal_total_cost"] <= result["naive_total_cost"]


def test_find_uncertain_probability_band_flags_low_accuracy_bins() -> None:
    stats = pd.DataFrame(
        {
            "mean_value": [0.1, 0.3, 0.5, 0.7, 0.9],
            "accuracy": [0.95, 0.60, 0.55, 0.62, 0.97],
        }
    )

    band = find_uncertain_probability_band(stats, min_acceptable_accuracy=0.8)

    assert band["lower"] == pytest.approx(0.3)
    assert band["upper"] == pytest.approx(0.7)


def test_find_uncertain_probability_band_returns_none_when_all_bins_acceptable() -> None:
    stats = pd.DataFrame({"mean_value": [0.1, 0.5, 0.9], "accuracy": [0.9, 0.95, 0.99]})

    band = find_uncertain_probability_band(stats, min_acceptable_accuracy=0.8)

    assert band["lower"] is None
    assert band["upper"] is None
