from __future__ import annotations

import numpy as np
import pytest

from loan_ai.human_ai.cost_model import (
    ACTION_APPROVE,
    ACTION_HUMAN,
    ACTION_REJECT,
    ACTION_SENIOR,
    compute_expected_costs,
    compute_realized_cost,
    select_min_cost_action,
)
from loan_ai.utils.config import CostModelConfig


@pytest.fixture
def cost_config() -> CostModelConfig:
    return CostModelConfig(
        cost_false_approval=5.0,
        cost_false_rejection=1.0,
        cost_human_review=0.3,
        cost_senior_review=0.6,
    )


def test_compute_expected_costs_approve_scales_with_p_reject(cost_config: CostModelConfig) -> None:
    p_reject = np.array([0.0, 0.5, 1.0])

    costs = compute_expected_costs(p_reject, cost_config)

    assert costs[ACTION_APPROVE] == pytest.approx([0.0, 2.5, 5.0])
    assert costs[ACTION_REJECT] == pytest.approx([1.0, 0.5, 0.0])
    assert (costs[ACTION_HUMAN] == cost_config.cost_human_review).all()
    assert (costs[ACTION_SENIOR] == cost_config.cost_senior_review).all()


def test_select_min_cost_action_picks_approve_for_low_risk(cost_config: CostModelConfig) -> None:
    p_reject = np.array([0.01])  # expected approve cost = 0.05, well under review cost 0.3

    costs = compute_expected_costs(p_reject, cost_config)
    action, min_cost = select_min_cost_action(costs)

    assert action[0] == ACTION_APPROVE
    assert min_cost[0] == pytest.approx(0.05)


def test_select_min_cost_action_picks_human_for_ambiguous_probability(
    cost_config: CostModelConfig,
) -> None:
    # p_reject=0.5 -> approve cost=2.5, reject cost=0.5, human=0.3, senior=0.6:
    # human review is cheapest.
    p_reject = np.array([0.5])

    costs = compute_expected_costs(p_reject, cost_config)
    action, _ = select_min_cost_action(costs)

    assert action[0] == ACTION_HUMAN


def test_compute_realized_cost_only_charges_actual_errors(cost_config: CostModelConfig) -> None:
    action = np.array([ACTION_APPROVE, ACTION_APPROVE, ACTION_REJECT, ACTION_REJECT])
    y_true = np.array([0, 1, 0, 1])  # 0=Approved, 1=Rejected

    realized = compute_realized_cost(action, y_true, cost_config)

    # approve+true Approved: correct, no cost. approve+true Rejected: false approval.
    # reject+true Approved: false rejection. reject+true Rejected: correct, no cost.
    expected = [0.0, cost_config.cost_false_approval, cost_config.cost_false_rejection, 0.0]
    assert realized == pytest.approx(expected)


def test_compute_realized_cost_human_and_senior_are_flat(cost_config: CostModelConfig) -> None:
    action = np.array([ACTION_HUMAN, ACTION_SENIOR])
    y_true = np.array([1, 0])

    realized = compute_realized_cost(action, y_true, cost_config)

    expected = [cost_config.cost_human_review, cost_config.cost_senior_review]
    assert realized == pytest.approx(expected)
