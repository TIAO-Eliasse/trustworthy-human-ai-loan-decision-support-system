"""Expected-cost framework for the four candidate loan decision actions.

Every routing decision in this module ultimately reduces to: which of
{approve, reject, human review, senior review} has the lowest *expected*
cost for this specific applicant? This module computes that expectation
from a calibrated probability alone — it has no notion of confidence
thresholds or business rules, which live in ``routing_rules.py`` and get
combined with this module's output in ``decision_policy.py``.

Target encoding (see ``loan_ai.feature_engineering.encoding.TargetEncoder``):
class 0 = "Approved", class 1 = "Rejected". So ``p_reject`` below is
``P(y=1)``, the model's calibrated probability that the application should
in fact be rejected.
"""

from __future__ import annotations

import numpy as np

from loan_ai.utils.config import CostModelConfig

ACTION_APPROVE = "approve"
ACTION_REJECT = "reject"
ACTION_HUMAN = "human"
ACTION_SENIOR = "senior"

ACTIONS = (ACTION_APPROVE, ACTION_REJECT, ACTION_HUMAN, ACTION_SENIOR)


def compute_expected_costs(
    p_reject: np.ndarray, config: CostModelConfig
) -> dict[str, np.ndarray]:
    """Compute the expected cost of each of the four actions, per sample.

    - ``approve``: expected cost is ``P(true=Rejected) * cost_false_approval``
      — we only pay a cost if the applicant we approved should have been
      rejected.
    - ``reject``: expected cost is ``P(true=Approved) * cost_false_rejection``.
    - ``human`` / ``senior``: flat operational cost, independent of
      ``p_reject`` — routing to a human is assumed to resolve the case
      correctly, so its cost is purely the price of that human's time, not
      a residual error cost.

    Args:
        p_reject: Calibrated ``P(y=1)`` (probability of "Rejected") per sample.
        config: Cost parameters.

    Returns:
        Dict keyed by action name (:data:`ACTIONS`), each an array of
        per-sample expected costs.
    """
    p_reject = np.asarray(p_reject, dtype=float)
    n = p_reject.shape[0]
    return {
        ACTION_APPROVE: p_reject * config.cost_false_approval,
        ACTION_REJECT: (1 - p_reject) * config.cost_false_rejection,
        ACTION_HUMAN: np.full(n, config.cost_human_review),
        ACTION_SENIOR: np.full(n, config.cost_senior_review),
    }


def select_min_cost_action(
    expected_costs: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Pick the cheapest action per sample.

    Args:
        expected_costs: Output of :func:`compute_expected_costs`.

    Returns:
        Tuple of ``(action, min_cost)`` arrays, one entry per sample.
        ``action`` holds strings from :data:`ACTIONS`.
    """
    stacked = np.stack([expected_costs[action] for action in ACTIONS], axis=1)
    best_index = np.argmin(stacked, axis=1)
    action = np.array(ACTIONS, dtype=object)[best_index]
    min_cost = stacked[np.arange(stacked.shape[0]), best_index]
    return action, min_cost


def compute_realized_cost(
    action: np.ndarray, y_true: np.ndarray, config: CostModelConfig
) -> np.ndarray:
    """Compute the actual (retrospective) cost of a taken action, given the truth.

    Used for offline policy comparison in ``simulation.py`` and
    ``evaluation.py``, where ground truth is available. Unlike
    :func:`compute_expected_costs`, this is a deterministic function of the
    realized outcome, not a probabilistic expectation.

    Args:
        action: Per-sample action taken, values in :data:`ACTIONS`.
        y_true: Ground-truth binary labels (1 = should have been Rejected).
        config: Cost parameters.

    Returns:
        Per-sample realized cost.
    """
    action = np.asarray(action, dtype=object)
    y_true = np.asarray(y_true, dtype=float)

    cost = np.zeros(action.shape[0], dtype=float)
    cost[(action == ACTION_APPROVE) & (y_true == 1)] = config.cost_false_approval
    cost[(action == ACTION_REJECT) & (y_true == 0)] = config.cost_false_rejection
    cost[action == ACTION_HUMAN] = config.cost_human_review
    cost[action == ACTION_SENIOR] = config.cost_senior_review
    return cost
