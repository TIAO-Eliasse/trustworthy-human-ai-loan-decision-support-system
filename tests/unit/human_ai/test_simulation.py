from __future__ import annotations

import numpy as np

from loan_ai.human_ai.decision_policy import (
    AUTOMATIC_APPROVAL,
    AUTOMATIC_REJECTION,
    HUMAN_REVIEW,
    make_routing_decisions,
)
from loan_ai.human_ai.simulation import (
    POLICY_NAMES,
    SimulationInputs,
    policy_always_ai,
    policy_always_human,
    policy_confidence_threshold,
    policy_cost_based,
    policy_risk_based,
    run_all_policies,
)
from loan_ai.utils.config import BusinessRulesConfig, CostModelConfig, SimulationConfig


def test_policy_always_ai_uses_predicted_class() -> None:
    result = policy_always_ai(np.array([0, 1, 0]))

    assert list(result) == [AUTOMATIC_APPROVAL, AUTOMATIC_REJECTION, AUTOMATIC_APPROVAL]


def test_policy_always_human_routes_everyone() -> None:
    result = policy_always_human(4)

    assert (result == HUMAN_REVIEW).all()


def test_policy_confidence_threshold_splits_on_cutoff() -> None:
    confidence = np.array([0.6, 0.9])
    y_pred = np.array([1, 0])

    result = policy_confidence_threshold(confidence, y_pred, threshold=0.8)

    assert result[0] == HUMAN_REVIEW
    assert result[1] == AUTOMATIC_APPROVAL


def test_policy_risk_based_splits_automatic_tier_by_predicted_class() -> None:
    # A perfect validation split (risk=0 everywhere) makes the lowest observed
    # confidence (0.6) both the auto and human threshold, so any confidence
    # >= 0.6 deterministically lands in the automatic tier.
    val_confidence = np.array([0.6, 0.7, 0.8, 0.9, 1.0])
    val_correct = np.array([1.0, 1.0, 1.0, 1.0, 1.0])

    confidence = np.array([0.99, 0.99])
    y_pred = np.array([0, 1])

    result = policy_risk_based(confidence, y_pred, val_confidence, val_correct)

    assert result[0] == AUTOMATIC_APPROVAL
    assert result[1] == AUTOMATIC_REJECTION


def test_policy_cost_based_matches_direct_cost_minimization() -> None:
    cost_config = CostModelConfig(
        cost_false_approval=5.0,
        cost_false_rejection=1.0,
        cost_human_review=0.3,
        cost_senior_review=0.6,
    )
    p_reject = np.array([0.01, 0.99, 0.5])

    result = policy_cost_based(p_reject, cost_config)

    assert list(result) == [AUTOMATIC_APPROVAL, AUTOMATIC_REJECTION, HUMAN_REVIEW]


def test_run_all_policies_returns_every_named_policy() -> None:
    cost_config = CostModelConfig(
        cost_false_approval=5.0,
        cost_false_rejection=1.0,
        cost_human_review=0.3,
        cost_senior_review=0.6,
    )
    business_config = BusinessRulesConfig(
        max_auto_uncertainty=1.0,
        max_auto_voting_disagreement=0.5,
        high_exposure_quantile=0.9,
        max_auto_ece=1.0,
    )
    simulation_config = SimulationConfig(assumed_human_accuracy=0.95, confidence_threshold=0.7)

    n = 20
    rng = np.random.RandomState(0)
    p_reject = rng.uniform(0, 1, size=n)
    confidence = np.maximum(p_reject, 1 - p_reject)
    y_pred = (p_reject >= 0.5).astype(int)
    val_confidence = rng.uniform(0.5, 1.0, size=100)
    val_correct = (rng.uniform(0, 1, size=100) < val_confidence).astype(float)

    adaptive_decision = make_routing_decisions(
        p_reject=p_reject,
        uncertainty_score=rng.uniform(0, 1, size=n),
        voting_disagreement=rng.uniform(0, 0.3, size=n),
        loan_amount=rng.uniform(0, 1, size=n),
        exposure_threshold=1e9,
        ece=0.05,
        cost_config=cost_config,
        business_config=business_config,
    )

    inputs = SimulationInputs(
        confidence=confidence,
        y_pred=y_pred,
        p_reject=p_reject,
        val_confidence=val_confidence,
        val_correct=val_correct,
        adaptive_decision=adaptive_decision,
    )

    result = run_all_policies(inputs, cost_config, simulation_config)

    assert set(result.keys()) == set(POLICY_NAMES)
    for decisions in result.values():
        assert len(decisions) == n
