"""Step 5: aggregate per-policy evaluation metrics.

Two kinds of numbers are computed here, and it is important not to blur
them together:

- **Measured** quantities, computed directly from real test-set labels:
  selective accuracy on automatically-decided samples, coverage, human
  intervention rate, realized cost, decision distribution.
- **Illustrative** quantities that require an assumption because this
  dataset has no recorded human-review outcomes: the overall accuracy of a
  policy that sends some samples to a human is only knowable if we assume
  how often that human is right. That assumption
  (``simulation.assumed_human_accuracy`` in config) is applied only to the
  ``illustrative_overall_accuracy`` field, kept clearly separate from the
  measured ``selective_accuracy`` field, so no chart or table can present a
  modeling assumption as an observed result.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from loan_ai.human_ai.cost_model import (
    ACTION_APPROVE,
    ACTION_HUMAN,
    ACTION_REJECT,
    ACTION_SENIOR,
    compute_realized_cost,
)
from loan_ai.human_ai.decision_policy import (
    AUTOMATIC_APPROVAL,
    AUTOMATIC_REJECTION,
    HUMAN_REVIEW,
    SENIOR_EXPERT_REVIEW,
)
from loan_ai.human_ai.simulation import POLICY_ALWAYS_HUMAN
from loan_ai.utils.config import CostModelConfig

_AUTOMATIC_STATES = {AUTOMATIC_APPROVAL, AUTOMATIC_REJECTION}
_HUMAN_STATES = {HUMAN_REVIEW, SENIOR_EXPERT_REVIEW}

_STATE_TO_ACTION = {
    AUTOMATIC_APPROVAL: ACTION_APPROVE,
    AUTOMATIC_REJECTION: ACTION_REJECT,
    HUMAN_REVIEW: ACTION_HUMAN,
    SENIOR_EXPERT_REVIEW: ACTION_SENIOR,
}


def evaluate_policy(
    policy_name: str,
    decision_state: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidence: np.ndarray,
    uncertainty_score: np.ndarray,
    cost_config: CostModelConfig,
    assumed_human_accuracy: float,
) -> dict[str, Any]:
    """Compute every Step 5 metric for a single routing policy.

    Args:
        policy_name: Human-readable policy name (see ``simulation.py``).
        decision_state: Per-sample decision-state labels for this policy.
        y_true: Ground-truth binary labels.
        y_pred: Model-predicted binary labels.
        confidence: Confidence score per sample.
        uncertainty_score: Composite uncertainty score per sample.
        cost_config: Expected-cost parameters (for realized-cost accounting).
        assumed_human_accuracy: Documented assumption used only for
            ``illustrative_overall_accuracy`` (see module docstring).

    Returns:
        A flat dict of scalar metrics plus a ``decision_distribution`` dict.
    """
    decision_state = np.asarray(decision_state, dtype=object)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(decision_state)

    automatic_mask = np.isin(decision_state, list(_AUTOMATIC_STATES))
    human_mask = np.isin(decision_state, list(_HUMAN_STATES))

    automation_rate = float(automatic_mask.mean())
    human_intervention_rate = float(human_mask.mean())

    n_automatic = int(automatic_mask.sum())
    selective_accuracy = (
        float((y_pred[automatic_mask] == y_true[automatic_mask]).mean())
        if n_automatic > 0
        else float("nan")
    )

    illustrative_overall_accuracy = (
        selective_accuracy * automation_rate
        if n_automatic > 0
        else 0.0
    ) + assumed_human_accuracy * human_intervention_rate

    action = np.array([_STATE_TO_ACTION[s] for s in decision_state], dtype=object)
    realized_cost = compute_realized_cost(action, y_true, cost_config)

    counts = pd.Series(decision_state).value_counts()
    decision_distribution = {label: int(counts.get(label, 0)) for label in _label_order()}

    return {
        "policy": policy_name,
        "n_samples": n,
        "automation_rate": automation_rate,
        "coverage": automation_rate,
        "human_intervention_rate": human_intervention_rate,
        "selective_accuracy": selective_accuracy,
        "illustrative_overall_accuracy": illustrative_overall_accuracy,
        "avg_confidence": float(np.asarray(confidence).mean()),
        "avg_uncertainty": float(np.asarray(uncertainty_score).mean()),
        "mean_expected_cost": float(realized_cost.mean()),
        "total_expected_cost": float(realized_cost.sum()),
        "decision_distribution": decision_distribution,
    }


def _label_order() -> list[str]:
    return [AUTOMATIC_APPROVAL, AUTOMATIC_REJECTION, HUMAN_REVIEW, SENIOR_EXPERT_REVIEW]


def evaluate_all_policies(
    policy_decisions: dict[str, np.ndarray],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidence: np.ndarray,
    uncertainty_score: np.ndarray,
    cost_config: CostModelConfig,
    assumed_human_accuracy: float,
) -> pd.DataFrame:
    """Evaluate every policy from ``simulation.run_all_policies`` and add human-savings.

    Args:
        policy_decisions: Output of :func:`~loan_ai.human_ai.simulation.run_all_policies`.
        y_true: Ground-truth binary labels.
        y_pred: Model-predicted binary labels.
        confidence: Confidence score per sample.
        uncertainty_score: Composite uncertainty score per sample.
        cost_config: Expected-cost parameters.
        assumed_human_accuracy: See :func:`evaluate_policy`.

    Returns:
        One row per policy, sorted in the same order as
        ``simulation.POLICY_NAMES``, with a ``human_savings_vs_always_human``
        column added: the reduction in total realized cost relative to
        routing everything to a human.
    """
    rows = [
        evaluate_policy(
            policy_name=name,
            decision_state=decision_state,
            y_true=y_true,
            y_pred=y_pred,
            confidence=confidence,
            uncertainty_score=uncertainty_score,
            cost_config=cost_config,
            assumed_human_accuracy=assumed_human_accuracy,
        )
        for name, decision_state in policy_decisions.items()
    ]
    results = pd.DataFrame(rows)

    baseline_row = results.loc[results["policy"] == POLICY_ALWAYS_HUMAN]
    baseline_cost = (
        float(baseline_row["total_expected_cost"].iloc[0])
        if not baseline_row.empty
        else float("nan")
    )
    results["human_savings_vs_always_human"] = baseline_cost - results["total_expected_cost"]

    return results
