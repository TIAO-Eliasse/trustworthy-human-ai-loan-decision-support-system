"""Step 4: simulate alternative routing policies for comparison against the
adaptive (cost + business-rule) policy this module actually proposes.

Every policy here produces the same four-way decision-state vocabulary as
``decision_policy.py`` (:data:`~loan_ai.human_ai.decision_policy.DECISION_STATE_LABELS`),
so they can all be scored with the same evaluation code in ``evaluation.py``.
This is what makes the "cost-based / adaptive routing beats a naive
threshold" claim falsifiable rather than asserted: every policy runs
against the same test set and is judged by the same metrics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from loan_ai.human_ai.cost_model import (
    ACTION_APPROVE,
    ACTION_HUMAN,
    ACTION_REJECT,
    ACTION_SENIOR,
    compute_expected_costs,
    select_min_cost_action,
)
from loan_ai.human_ai.decision_policy import (
    AUTOMATIC_APPROVAL,
    AUTOMATIC_REJECTION,
    HUMAN_REVIEW,
    SENIOR_EXPERT_REVIEW,
    RoutingDecision,
)
from loan_ai.uncertainty.thresholds import (
    AUTOMATIC_DECISION,
    discover_decision_thresholds,
    route_decision,
)
from loan_ai.utils.config import CostModelConfig, SimulationConfig

POLICY_ALWAYS_AI = "Always AI"
POLICY_ALWAYS_HUMAN = "Always Human"
POLICY_CONFIDENCE_THRESHOLD = "Confidence Threshold"
POLICY_RISK_BASED = "Risk-Based Routing"
POLICY_COST_BASED = "Cost-Based Routing"
POLICY_ADAPTIVE = "Adaptive Routing"

POLICY_NAMES = [
    POLICY_ALWAYS_AI,
    POLICY_ALWAYS_HUMAN,
    POLICY_CONFIDENCE_THRESHOLD,
    POLICY_RISK_BASED,
    POLICY_COST_BASED,
    POLICY_ADAPTIVE,
]

_ACTION_TO_AUTO_STATE = {ACTION_APPROVE: AUTOMATIC_APPROVAL, ACTION_REJECT: AUTOMATIC_REJECTION}


def policy_always_ai(y_pred: np.ndarray) -> np.ndarray:
    """100% automation: trust the model's own predicted class, always."""
    y_pred = np.asarray(y_pred)
    return np.where(y_pred == 1, AUTOMATIC_REJECTION, AUTOMATIC_APPROVAL)


def policy_always_human(n: int) -> np.ndarray:
    """0% automation: every case goes to Human Review."""
    return np.full(n, HUMAN_REVIEW, dtype=object)


def policy_confidence_threshold(
    confidence: np.ndarray, y_pred: np.ndarray, threshold: float
) -> np.ndarray:
    """The naive baseline this module deliberately avoids as its *only* mechanism.

    A single global cutoff on confidence: above it, trust the AI's
    predicted class; below it, always Human Review (never Senior, since a
    single threshold has no second tier to escalate further with).
    """
    confidence = np.asarray(confidence, dtype=float)
    y_pred = np.asarray(y_pred)
    auto = confidence >= threshold
    state = np.full(confidence.shape, HUMAN_REVIEW, dtype=object)
    state[auto & (y_pred == 0)] = AUTOMATIC_APPROVAL
    state[auto & (y_pred == 1)] = AUTOMATIC_REJECTION
    return state


def policy_risk_based(
    confidence: np.ndarray,
    y_pred: np.ndarray,
    val_confidence: np.ndarray,
    val_correct: np.ndarray,
) -> np.ndarray:
    """Module 4's own data-driven three-tier thresholds, reused as a baseline.

    Thresholds are derived from validation risk budgets (same methodology
    as Module 4), then the "Automatic AI Decision" tier is split into
    Approval/Rejection by predicted class. This isolates the effect of
    *adding an explicit cost model and business rules* (this module's
    contribution) from the effect of data-driven thresholds alone (already
    present in Module 4).
    """
    thresholds = discover_decision_thresholds(val_confidence, val_correct)
    route = route_decision(confidence, thresholds["auto_threshold"], thresholds["human_threshold"])
    y_pred = np.asarray(y_pred)

    state = np.where(route == AUTOMATIC_DECISION, "", route)
    state = state.astype(object)
    auto_mask = route == AUTOMATIC_DECISION
    state[auto_mask & (y_pred == 0)] = AUTOMATIC_APPROVAL
    state[auto_mask & (y_pred == 1)] = AUTOMATIC_REJECTION
    return state


def policy_cost_based(p_reject: np.ndarray, cost_config: CostModelConfig) -> np.ndarray:
    """Pure expected-cost minimization, with no business-rule floors.

    Isolates the effect of the expected-cost framework alone, before the
    safety-rail business rules are layered on top (that combination is
    :data:`POLICY_ADAPTIVE`, i.e. the actual router in ``router.py``).
    """
    expected_costs = compute_expected_costs(p_reject, cost_config)
    action, _ = select_min_cost_action(expected_costs)

    action_to_state = {
        ACTION_APPROVE: AUTOMATIC_APPROVAL,
        ACTION_REJECT: AUTOMATIC_REJECTION,
        ACTION_HUMAN: HUMAN_REVIEW,
        ACTION_SENIOR: SENIOR_EXPERT_REVIEW,
    }
    return np.array([action_to_state[a] for a in action], dtype=object)


def policy_adaptive(decision: RoutingDecision) -> np.ndarray:
    """The proposed policy: expected cost + business-rule floors (``router.py``)."""
    return decision.decision_state


@dataclass
class SimulationInputs:
    """Everything every policy function needs, gathered in one place."""

    confidence: np.ndarray
    y_pred: np.ndarray
    p_reject: np.ndarray
    val_confidence: np.ndarray
    val_correct: np.ndarray
    adaptive_decision: RoutingDecision


def run_all_policies(
    inputs: SimulationInputs, cost_config: CostModelConfig, simulation_config: SimulationConfig
) -> dict[str, np.ndarray]:
    """Run every comparison policy on the same test-set inputs.

    Args:
        inputs: Shared per-sample signals (see :class:`SimulationInputs`).
        cost_config: Expected-cost parameters, shared with the adaptive router.
        simulation_config: Baseline-policy parameters (confidence threshold).

    Returns:
        Dict mapping each policy name in :data:`POLICY_NAMES` to its
        per-sample decision-state array.
    """
    n = len(inputs.confidence)
    return {
        POLICY_ALWAYS_AI: policy_always_ai(inputs.y_pred),
        POLICY_ALWAYS_HUMAN: policy_always_human(n),
        POLICY_CONFIDENCE_THRESHOLD: policy_confidence_threshold(
            inputs.confidence, inputs.y_pred, simulation_config.confidence_threshold
        ),
        POLICY_RISK_BASED: policy_risk_based(
            inputs.confidence, inputs.y_pred, inputs.val_confidence, inputs.val_correct
        ),
        POLICY_COST_BASED: policy_cost_based(inputs.p_reject, cost_config),
        POLICY_ADAPTIVE: policy_adaptive(inputs.adaptive_decision),
    }
