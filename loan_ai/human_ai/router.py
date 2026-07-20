"""Per-dataset routing orchestration.

Ties together the calibrated model + extracted Random Forest (Module 3/4),
uncertainty measures (reusing ``loan_ai.uncertainty`` rather than
duplicating them), the expected-cost framework (``cost_model.py``), and
business rules (``routing_rules.py``) into one routed decision per sample
via ``decision_policy.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from loan_ai.calibration.metrics import compute_calibration_metrics
from loan_ai.human_ai.decision_policy import RoutingDecision, make_routing_decisions
from loan_ai.uncertainty.report import UncertaintyProfile, compute_uncertainty_profile
from loan_ai.utils.config import BusinessRulesConfig, CostModelConfig
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)

# ColumnTransformer-prefixed name of the loan_amount feature in the
# processed splits (see loan_ai/preprocessing/pipeline.py).
LOAN_AMOUNT_COLUMN = "numeric__loan_amount"


@dataclass
class RoutedDataset:
    """Everything computed while routing one dataset split."""

    profile: UncertaintyProfile
    calibration_check: dict[str, Any]
    decision: RoutingDecision
    exposure_threshold: float


def compute_exposure_threshold(X_val: pd.DataFrame, quantile: float) -> float:
    """Data-driven high-exposure loan-amount cutoff, derived from validation.

    Args:
        X_val: Validation feature matrix (must contain ``LOAN_AMOUNT_COLUMN``).
        quantile: Quantile in (0, 1), e.g. 0.9 for "top 10% by loan amount".

    Returns:
        The loan-amount value at that quantile (in whatever units/scale the
        processed feature is in — a data-driven quantile is scale-invariant,
        so this is correct whether or not the column has been standardized).
    """
    return float(X_val[LOAN_AMOUNT_COLUMN].quantile(quantile))


def route(
    model: Any,
    rf: Any,
    X: pd.DataFrame,
    y: pd.Series,
    entropy_base: float | None,
    exposure_threshold: float,
    cost_config: CostModelConfig,
    business_config: BusinessRulesConfig,
) -> RoutedDataset:
    """Compute the full Human-AI routing decision for one dataset split.

    Steps: compute the Module 4 uncertainty profile, verify calibration
    quality on this split (feeds the calibration-quality business rule),
    then combine everything via :func:`~loan_ai.human_ai.decision_policy.make_routing_decisions`.

    Args:
        model: The calibrated model (used for predictions).
        rf: The unwrapped Random Forest (used for per-tree measures).
        X: Feature matrix.
        y: True labels.
        entropy_base: Log base for entropy (``None`` = natural log).
        exposure_threshold: High-exposure loan-amount cutoff, from
            :func:`compute_exposure_threshold` on the validation split.
        cost_config: Expected-cost parameters.
        business_config: Business-rule thresholds.

    Returns:
        A :class:`RoutedDataset` with the uncertainty profile, calibration
        check, and final routing decision.
    """
    profile = compute_uncertainty_profile(model, rf, X, y, entropy_base)
    calibration_check = compute_calibration_metrics(
        profile.y_true, profile.y_pred, profile.y_proba_positive, n_bins=10
    )
    logger.info(
        "Calibration check for routing: ECE=%.4f, Brier=%.4f",
        calibration_check["ece"],
        calibration_check["brier_score"],
    )

    loan_amount = X[LOAN_AMOUNT_COLUMN].to_numpy()
    decision = make_routing_decisions(
        p_reject=profile.y_proba_positive,
        uncertainty_score=profile.uncertainty_score,
        voting_disagreement=profile.voting_disagreement,
        loan_amount=loan_amount,
        exposure_threshold=exposure_threshold,
        ece=calibration_check["ece"],
        cost_config=cost_config,
        business_config=business_config,
    )

    decision_counts = pd.Series(decision.decision_state).value_counts()
    logger.info("Decision distribution: %s", decision_counts.to_dict())

    return RoutedDataset(
        profile=profile,
        calibration_check=calibration_check,
        decision=decision,
        exposure_threshold=exposure_threshold,
    )


def build_routing_results_table(X: pd.DataFrame, routed: RoutedDataset) -> pd.DataFrame:
    """Assemble the full per-sample audit table (persisted as ``routing_results.csv``).

    Args:
        X: The feature matrix that was routed (same split as ``routed``).
        routed: Output of :func:`route`.

    Returns:
        One row per sample with every signal that fed the decision, the
        expected cost of each candidate action, which business rules fired,
        and the final decision state.
    """
    profile = routed.profile
    decision = routed.decision
    n = len(profile.y_true)

    table = pd.DataFrame(
        {
            "loan_amount": X[LOAN_AMOUNT_COLUMN].to_numpy(),
            "true_label": profile.y_true,
            "predicted_class": profile.y_pred,
            "predicted_proba_reject": profile.y_proba_positive,
            "correct": profile.correct,
            "confidence": profile.confidence,
            "entropy": profile.entropy,
            "voting_disagreement": profile.voting_disagreement,
            "uncertainty_score": profile.uncertainty_score,
            "expected_cost_approve": decision.expected_costs["approve"],
            "expected_cost_reject": decision.expected_costs["reject"],
            "expected_cost_human": decision.expected_costs["human"],
            "expected_cost_senior": decision.expected_costs["senior"],
            "cost_minimizing_action": decision.cost_minimizing_action,
            "min_expected_cost": decision.min_expected_cost,
        }
    )
    for rule_name, triggered_mask in decision.business_rules.triggered.items():
        table[f"rule_{rule_name}_triggered"] = np.asarray(triggered_mask, dtype=bool)
    table["business_rule_floor"] = decision.business_rules.floor
    table["decision_state"] = decision.decision_state

    assert len(table) == n
    return table
