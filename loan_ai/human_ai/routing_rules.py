"""Business rules: safety-rail escalation floors on top of cost-minimization.

Each rule below inspects one signal (composite uncertainty, tree-ensemble
disagreement, loan exposure, global calibration quality) and, if triggered,
demands a *minimum* level of human involvement for the affected samples.
Rules are combined by taking the maximum floor across all of them (the
strictest rule wins) in :func:`apply_business_rules`.

Critically, a floor can only push a decision *up* (toward more human
oversight) relative to what cost-minimization alone would pick — never
down. This asymmetry is deliberate: cost-optimality is what determines the
default action, but no configured business rule may ever make the system
*less* cautious than pure cost-minimization already is. New rules can be
added here without touching ``decision_policy.py`` or ``router.py``, which
only depend on the aggregate floor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from loan_ai.utils.config import BusinessRulesConfig

NO_ESCALATION = 0
HUMAN_REVIEW_FLOOR = 1
SENIOR_REVIEW_FLOOR = 2


@dataclass
class BusinessRuleResult:
    """Per-sample escalation floor plus a per-rule audit trail."""

    floor: np.ndarray
    triggered: dict[str, np.ndarray] = field(default_factory=dict)


def rule_uncertainty_ceiling(
    uncertainty_score: np.ndarray, config: BusinessRulesConfig
) -> np.ndarray:
    """Escalate to at least Human Review when composite uncertainty is too high.

    A high entropy/tree-variance blend means the model itself is unsure,
    regardless of how cheap an error would be — automating on a coin-flip
    prediction is never acceptable, even for a low-stakes applicant.
    """
    uncertainty_score = np.asarray(uncertainty_score, dtype=float)
    return np.where(
        uncertainty_score > config.max_auto_uncertainty, HUMAN_REVIEW_FLOOR, NO_ESCALATION
    )


def rule_disagreement_ceiling(
    voting_disagreement: np.ndarray, config: BusinessRulesConfig
) -> np.ndarray:
    """Escalate to at least Human Review when the Random Forest's trees disagree too much.

    Distinct from ``rule_uncertainty_ceiling``: this fires on epistemic
    disagreement between individually-trained trees, which a single
    calibrated probability can mask (many trees can each be moderately
    confident while splitting on opposite classes).
    """
    voting_disagreement = np.asarray(voting_disagreement, dtype=float)
    return np.where(
        voting_disagreement > config.max_auto_voting_disagreement, HUMAN_REVIEW_FLOOR, NO_ESCALATION
    )


def rule_high_exposure(loan_amount: np.ndarray, exposure_threshold: float) -> np.ndarray:
    """Escalate to at least Human Review for high-exposure loan amounts.

    Even a confident, cheap-to-be-wrong-about prediction deserves a second
    look when the dollar amount at stake is unusually large — a proxy for
    "how much does a single mistake here cost the business beyond what the
    flat false-approval/false-rejection cost captures". The threshold is
    the validation set's ``high_exposure_quantile`` (config), so it adapts
    to the actual loan-amount distribution rather than a fixed dollar figure.
    """
    loan_amount = np.asarray(loan_amount, dtype=float)
    return np.where(loan_amount > exposure_threshold, HUMAN_REVIEW_FLOOR, NO_ESCALATION)


def rule_calibration_quality_gate(ece: float, config: BusinessRulesConfig, n: int) -> np.ndarray:
    """Disable full automation system-wide if the model's calibration has drifted.

    Unlike the other rules, this one is a single global check (the test-set
    ECE from Module 3/4), not a per-sample signal: if calibration quality
    has degraded past ``max_auto_ece``, the probabilities driving the cost
    model can no longer be trusted for *any* automatic decision, so every
    sample is floored to at least Human Review until the model is
    recalibrated. This is what ties this module's decision routing to the
    calibration quality prerequisite established in Module 3.
    """
    floor_value = HUMAN_REVIEW_FLOOR if ece > config.max_auto_ece else NO_ESCALATION
    return np.full(n, floor_value)


def apply_business_rules(
    uncertainty_score: np.ndarray,
    voting_disagreement: np.ndarray,
    loan_amount: np.ndarray,
    exposure_threshold: float,
    ece: float,
    config: BusinessRulesConfig,
) -> BusinessRuleResult:
    """Evaluate every business rule and combine them into one escalation floor.

    Args:
        uncertainty_score: Composite uncertainty score per sample.
        voting_disagreement: Random Forest voting disagreement per sample.
        loan_amount: Raw (unscaled) loan amount per sample.
        exposure_threshold: Loan-amount cutoff for :func:`rule_high_exposure`,
            derived from validation data (see ``router.py``).
        ece: Global test-set Expected Calibration Error.
        config: Business-rule thresholds.

    Returns:
        A :class:`BusinessRuleResult` with the combined per-sample floor
        (the strictest rule wins) and each individual rule's trigger mask.
    """
    n = len(uncertainty_score)
    triggered = {
        "uncertainty_ceiling": rule_uncertainty_ceiling(uncertainty_score, config)
        > NO_ESCALATION,
        "disagreement_ceiling": rule_disagreement_ceiling(voting_disagreement, config)
        > NO_ESCALATION,
        "high_exposure": rule_high_exposure(loan_amount, exposure_threshold) > NO_ESCALATION,
        "calibration_quality_gate": rule_calibration_quality_gate(ece, config, n)
        > NO_ESCALATION,
    }
    floor = np.maximum.reduce(
        [
            rule_uncertainty_ceiling(uncertainty_score, config),
            rule_disagreement_ceiling(voting_disagreement, config),
            rule_high_exposure(loan_amount, exposure_threshold),
            rule_calibration_quality_gate(ece, config, n),
        ]
    )
    return BusinessRuleResult(floor=floor, triggered=triggered)
