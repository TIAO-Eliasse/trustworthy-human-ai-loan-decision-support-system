from __future__ import annotations

import numpy as np
import pytest

from loan_ai.human_ai.decision_policy import (
    AUTOMATIC_APPROVAL,
    AUTOMATIC_REJECTION,
    HUMAN_REVIEW,
    SENIOR_EXPERT_REVIEW,
    make_routing_decisions,
)
from loan_ai.utils.config import BusinessRulesConfig, CostModelConfig


@pytest.fixture
def cost_config() -> CostModelConfig:
    return CostModelConfig(
        cost_false_approval=5.0,
        cost_false_rejection=1.0,
        cost_human_review=0.3,
        cost_senior_review=0.6,
    )


@pytest.fixture
def lenient_business_config() -> BusinessRulesConfig:
    # Thresholds high enough that no rule ever fires -- isolates cost-minimization.
    return BusinessRulesConfig(
        max_auto_uncertainty=1.0,
        max_auto_voting_disagreement=0.5,
        high_exposure_quantile=0.9,
        max_auto_ece=1.0,
    )


def test_pure_cost_minimization_when_no_business_rule_fires(
    cost_config: CostModelConfig, lenient_business_config: BusinessRulesConfig
) -> None:
    # p_reject=0.01 -> approve cheapest; p_reject=0.99 -> reject cheapest;
    # p_reject=0.5 -> human review cheapest (see test_cost_model.py).
    p_reject = np.array([0.01, 0.99, 0.5])

    decision = make_routing_decisions(
        p_reject=p_reject,
        uncertainty_score=np.zeros(3),
        voting_disagreement=np.zeros(3),
        loan_amount=np.zeros(3),
        exposure_threshold=1e9,
        ece=0.0,
        cost_config=cost_config,
        business_config=lenient_business_config,
    )

    assert list(decision.decision_state) == [AUTOMATIC_APPROVAL, AUTOMATIC_REJECTION, HUMAN_REVIEW]


def test_business_rule_floor_overrides_a_cheap_automatic_decision(
    cost_config: CostModelConfig,
) -> None:
    # p_reject=0.01 would normally be a cheap Automatic Approval, but a strict
    # uncertainty ceiling should escalate it to at least Human Review.
    strict_business_config = BusinessRulesConfig(
        max_auto_uncertainty=0.1,
        max_auto_voting_disagreement=0.5,
        high_exposure_quantile=0.9,
        max_auto_ece=1.0,
    )

    decision = make_routing_decisions(
        p_reject=np.array([0.01]),
        uncertainty_score=np.array([0.9]),  # above max_auto_uncertainty
        voting_disagreement=np.array([0.0]),
        loan_amount=np.array([0.0]),
        exposure_threshold=1e9,
        ece=0.0,
        cost_config=cost_config,
        business_config=strict_business_config,
    )

    assert decision.decision_state[0] == HUMAN_REVIEW
    assert decision.business_rules.triggered["uncertainty_ceiling"][0]


def test_cost_minimizing_senior_action_is_never_downgraded_by_a_lenient_floor(
    cost_config: CostModelConfig, lenient_business_config: BusinessRulesConfig
) -> None:
    # A very expensive human/senior review relative to cost_false_rejection
    # should never happen with these defaults, but confirm severity=2 (senior)
    # is preserved when no rule fires (floor=0 can't downgrade it).
    cheap_senior_config = cost_config.model_copy(
        update={"cost_human_review": 10.0, "cost_senior_review": 0.05}
    )

    decision = make_routing_decisions(
        p_reject=np.array([0.5]),
        uncertainty_score=np.zeros(1),
        voting_disagreement=np.zeros(1),
        loan_amount=np.zeros(1),
        exposure_threshold=1e9,
        ece=0.0,
        cost_config=cheap_senior_config,
        business_config=lenient_business_config,
    )

    assert decision.decision_state[0] == SENIOR_EXPERT_REVIEW
