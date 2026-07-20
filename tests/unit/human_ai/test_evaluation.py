from __future__ import annotations

import numpy as np
import pytest

from loan_ai.human_ai.decision_policy import AUTOMATIC_APPROVAL, AUTOMATIC_REJECTION, HUMAN_REVIEW
from loan_ai.human_ai.evaluation import evaluate_all_policies, evaluate_policy
from loan_ai.human_ai.simulation import POLICY_ALWAYS_HUMAN
from loan_ai.utils.config import CostModelConfig


@pytest.fixture
def cost_config() -> CostModelConfig:
    return CostModelConfig(
        cost_false_approval=5.0,
        cost_false_rejection=1.0,
        cost_human_review=0.3,
        cost_senior_review=0.6,
    )


def test_evaluate_policy_measures_selective_accuracy_on_automatic_only(
    cost_config: CostModelConfig,
) -> None:
    # 2 automatic (1 correct, 1 wrong), 2 human review.
    decision_state = np.array(
        [AUTOMATIC_APPROVAL, AUTOMATIC_REJECTION, HUMAN_REVIEW, HUMAN_REVIEW], dtype=object
    )
    y_true = np.array([0, 0, 1, 0])
    y_pred = np.array([0, 1, 1, 0])  # second automatic decision (predict reject) is wrong

    result = evaluate_policy(
        policy_name="test",
        decision_state=decision_state,
        y_true=y_true,
        y_pred=y_pred,
        confidence=np.array([0.9, 0.9, 0.6, 0.6]),
        uncertainty_score=np.array([0.1, 0.1, 0.5, 0.5]),
        cost_config=cost_config,
        assumed_human_accuracy=0.9,
    )

    assert result["automation_rate"] == pytest.approx(0.5)
    assert result["human_intervention_rate"] == pytest.approx(0.5)
    assert result["selective_accuracy"] == pytest.approx(0.5)
    # illustrative = selective_accuracy*automation_rate + assumed_human_accuracy*human_rate
    assert result["illustrative_overall_accuracy"] == pytest.approx(0.5 * 0.5 + 0.9 * 0.5)


def test_evaluate_policy_realized_cost_matches_false_approval(cost_config: CostModelConfig) -> None:
    # One sample: model approves (predicted 0) but truth is Rejected (1) -> false approval.
    decision_state = np.array([AUTOMATIC_APPROVAL], dtype=object)
    y_true = np.array([1])
    y_pred = np.array([0])

    result = evaluate_policy(
        policy_name="test",
        decision_state=decision_state,
        y_true=y_true,
        y_pred=y_pred,
        confidence=np.array([0.9]),
        uncertainty_score=np.array([0.1]),
        cost_config=cost_config,
        assumed_human_accuracy=0.9,
    )

    assert result["mean_expected_cost"] == pytest.approx(cost_config.cost_false_approval)


def test_evaluate_all_policies_human_savings_relative_to_always_human(
    cost_config: CostModelConfig,
) -> None:
    y_true = np.array([0, 1])
    y_pred = np.array([0, 1])
    confidence = np.array([0.9, 0.9])
    uncertainty_score = np.array([0.1, 0.1])

    policy_decisions = {
        POLICY_ALWAYS_HUMAN: np.array([HUMAN_REVIEW, HUMAN_REVIEW], dtype=object),
        "Perfect Automatic": np.array([AUTOMATIC_APPROVAL, AUTOMATIC_REJECTION], dtype=object),
    }

    results = evaluate_all_policies(
        policy_decisions=policy_decisions,
        y_true=y_true,
        y_pred=y_pred,
        confidence=confidence,
        uncertainty_score=uncertainty_score,
        cost_config=cost_config,
        assumed_human_accuracy=0.9,
    )

    always_human_mask = results["policy"] == POLICY_ALWAYS_HUMAN
    always_human_cost = results.loc[always_human_mask, "total_expected_cost"].iloc[0]
    perfect_row = results.loc[results["policy"] == "Perfect Automatic"].iloc[0]

    # Perfect automatic policy has zero realized cost (both decisions correct).
    assert perfect_row["total_expected_cost"] == pytest.approx(0.0)
    assert perfect_row["human_savings_vs_always_human"] == pytest.approx(always_human_cost)
