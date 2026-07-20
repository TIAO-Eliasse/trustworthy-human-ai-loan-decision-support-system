"""Combines expected-cost minimization (``cost_model.py``) with business-rule
escalation floors (``routing_rules.py``) into the final four-way decision.

This is the module's central design point, requested explicitly instead of
a single "if confidence > threshold" rule: the *default* action is whatever
minimizes expected cost, but business rules can force more human oversight
than cost-minimization alone would choose. The two signals are combined by
comparing severities on a single ordinal scale (automatic < human <
senior) and keeping the stricter of the two — cost-minimization can never
be used to justify *less* oversight than a triggered business rule demands.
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
from loan_ai.human_ai.routing_rules import BusinessRuleResult, apply_business_rules
from loan_ai.utils.config import BusinessRulesConfig, CostModelConfig

AUTOMATIC_APPROVAL = "Automatic Approval"
AUTOMATIC_REJECTION = "Automatic Rejection"
HUMAN_REVIEW = "Human Review"
SENIOR_EXPERT_REVIEW = "Senior Expert Review"

DECISION_STATE_LABELS = [
    AUTOMATIC_APPROVAL,
    AUTOMATIC_REJECTION,
    HUMAN_REVIEW,
    SENIOR_EXPERT_REVIEW,
]

# Ordinal severity of the action a cost-minimizing choice implies, on the
# same scale as routing_rules' escalation floor (0=automatic, 1=human,
# 2=senior). Used to determine whether a business-rule floor overrides it.
_ACTION_SEVERITY = {
    ACTION_APPROVE: 0,
    ACTION_REJECT: 0,
    ACTION_HUMAN: 1,
    ACTION_SENIOR: 2,
}


@dataclass
class RoutingDecision:
    """Full per-sample routing decision, with every intermediate signal kept
    for auditability (``routing_results.csv`` persists all of this)."""

    expected_costs: dict[str, np.ndarray]
    cost_minimizing_action: np.ndarray
    min_expected_cost: np.ndarray
    business_rules: BusinessRuleResult
    decision_state: np.ndarray
    severity: np.ndarray


def _severity_to_state(severity: np.ndarray, cost_minimizing_action: np.ndarray) -> np.ndarray:
    """Map final severity + the original cost-minimizing action to a decision label.

    Severity 0 keeps the cost-minimizing action's approve/reject direction
    (a business-rule floor never fires at severity 0, since 0 is the
    lowest possible floor). Severity 1/2 always resolve to Human/Senior
    Review regardless of what the original action was, since an escalation
    floor overrides the automatic direction entirely.
    """
    state = np.full(severity.shape, SENIOR_EXPERT_REVIEW, dtype=object)
    state[severity == 1] = HUMAN_REVIEW
    auto_mask = severity == 0
    state[auto_mask & (cost_minimizing_action == ACTION_APPROVE)] = AUTOMATIC_APPROVAL
    state[auto_mask & (cost_minimizing_action == ACTION_REJECT)] = AUTOMATIC_REJECTION
    return state


def make_routing_decisions(
    p_reject: np.ndarray,
    uncertainty_score: np.ndarray,
    voting_disagreement: np.ndarray,
    loan_amount: np.ndarray,
    exposure_threshold: float,
    ece: float,
    cost_config: CostModelConfig,
    business_config: BusinessRulesConfig,
) -> RoutingDecision:
    """Compute the final four-way decision for every sample.

    Steps: (1) compute expected cost of each of the four actions and pick
    the cheapest one, (2) evaluate business rules to get a per-sample
    escalation floor, (3) combine by taking the stricter (higher-severity)
    of the two.

    Args:
        p_reject: Calibrated ``P(y=1)`` ("Rejected") per sample.
        uncertainty_score: Composite uncertainty score per sample (Module 4).
        voting_disagreement: Random Forest voting disagreement per sample.
        loan_amount: Raw loan amount per sample.
        exposure_threshold: High-exposure cutoff (validation-derived quantile).
        ece: Global test-set Expected Calibration Error.
        cost_config: Expected-cost parameters.
        business_config: Business-rule thresholds.

    Returns:
        A :class:`RoutingDecision` with every intermediate signal.
    """
    expected_costs = compute_expected_costs(p_reject, cost_config)
    cost_minimizing_action, min_expected_cost = select_min_cost_action(expected_costs)

    business_rules = apply_business_rules(
        uncertainty_score=uncertainty_score,
        voting_disagreement=voting_disagreement,
        loan_amount=loan_amount,
        exposure_threshold=exposure_threshold,
        ece=ece,
        config=business_config,
    )

    action_severity = np.array(
        [_ACTION_SEVERITY[action] for action in cost_minimizing_action], dtype=int
    )
    final_severity = np.maximum(action_severity, business_rules.floor)
    decision_state = _severity_to_state(final_severity, cost_minimizing_action)

    return RoutingDecision(
        expected_costs=expected_costs,
        cost_minimizing_action=cost_minimizing_action,
        min_expected_cost=min_expected_cost,
        business_rules=business_rules,
        decision_state=decision_state,
        severity=final_severity,
    )
