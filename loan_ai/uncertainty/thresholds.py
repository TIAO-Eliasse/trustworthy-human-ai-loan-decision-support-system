"""Data-driven thresholds: confidence tiers and decision-routing cutoffs.

Both are derived from the *distribution* of the data (validation split),
never hardcoded constants — satisfying the "avoid arbitrary thresholds"
requirement by construction.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)

CONFIDENCE_TIER_LABELS = ["Very Low", "Low", "Medium", "High", "Very High"]

AUTOMATIC_DECISION = "Automatic AI Decision"
HUMAN_REVIEW = "Human Review"
SENIOR_EXPERT_REVIEW = "Senior Expert Review"


def compute_confidence_tier_edges(
    reference_confidence: np.ndarray, n_tiers: int = 5
) -> np.ndarray:
    """Compute quantile-based confidence tier edges from a reference distribution.

    Args:
        reference_confidence: Confidence scores to derive quantile edges
            from — should be the *validation* set's confidence, never test,
            so the tier boundaries aren't fit on the data they'll later be
            reported against.
        n_tiers: Number of tiers (default 5: Very Low/Low/Medium/High/Very High).

    Returns:
        Array of ``n_tiers - 1`` interior quantile edges.
    """
    quantile_points = np.linspace(0, 100, n_tiers + 1)[1:-1]
    return np.percentile(reference_confidence, quantile_points)


def assign_confidence_tier(
    confidence: np.ndarray, edges: np.ndarray, labels: list[str] | None = None
) -> np.ndarray:
    """Label each confidence score with a tier, using pre-computed edges.

    Args:
        confidence: Confidence scores to label.
        edges: Interior quantile edges from :func:`compute_confidence_tier_edges`.
        labels: Tier labels, low to high. Defaults to ``CONFIDENCE_TIER_LABELS``.

    Returns:
        Array of tier label strings, one per sample.
    """
    labels = labels or CONFIDENCE_TIER_LABELS
    if len(labels) != len(edges) + 1:
        raise ValueError(
            f"Expected {len(edges) + 1} labels for {len(edges)} edges, got {len(labels)}"
        )
    bin_index = np.searchsorted(edges, confidence, side="right")
    return np.array(labels)[bin_index]


def discover_decision_thresholds(
    confidence: np.ndarray,
    correct: np.ndarray,
    auto_risk_factor: float = 0.5,
    human_risk_factor: float = 1.0,
) -> dict[str, Any]:
    """Data-drive the Automatic / Human / Senior-expert decision thresholds.

    Methodology: scan every observed confidence value (on the *validation*
    set, to avoid fitting thresholds on the data they'll be evaluated
    against) as a candidate cutoff. For each candidate, compute the risk
    (error rate) among samples retained at or above it. The **Automatic AI
    Decision** threshold is the lowest confidence value whose retained risk
    is still within ``auto_risk_factor`` of the model's overall error rate
    (default: at most half — "only automate where the model is at least
    twice as reliable as its typical behavior"). The **Human Review**
    threshold is the lowest confidence value within ``human_risk_factor`` of
    the overall error rate (default: at least as reliable as average).
    Anything below the Human Review threshold is escalated to
    **Senior Expert Review**. Both risk budgets are expressed relative to
    the model's own overall error rate, not an arbitrary global constant,
    so the thresholds adapt automatically to how good or bad the model is.

    Args:
        confidence: Validation-set confidence scores.
        correct: Validation-set correctness indicator (1 if the model's
            prediction matched the true label, else 0).
        auto_risk_factor: Risk budget for automatic decisions, as a
            multiple of the overall error rate.
        human_risk_factor: Risk budget for human review, as a multiple of
            the overall error rate.

    Returns:
        Dict with ``auto_threshold``, ``human_threshold``, ``overall_error_rate``,
        ``risk_at_auto``, ``coverage_at_auto``, ``risk_at_human``,
        ``coverage_at_human``, and a human-readable ``justification`` string.
    """
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    overall_error_rate = float(1 - correct.mean())

    candidates = np.unique(confidence)
    auto_target = overall_error_rate * auto_risk_factor
    human_target = overall_error_rate * human_risk_factor

    def _risk_coverage_at(threshold: float) -> tuple[float, float]:
        mask = confidence >= threshold
        if not mask.any():
            return float("nan"), 0.0
        return float(1 - correct[mask].mean()), float(mask.mean())

    def _lowest_threshold_meeting(target_risk: float) -> float:
        # Scan candidates from lowest to highest; the lowest threshold whose
        # retained-risk is still within budget maximizes coverage under that budget.
        for candidate in candidates:
            risk, _ = _risk_coverage_at(candidate)
            if risk <= target_risk:
                return float(candidate)
        return float(candidates.max())  # only the single most-confident bucket qualifies

    auto_threshold = _lowest_threshold_meeting(auto_target)
    human_threshold = _lowest_threshold_meeting(human_target)
    human_threshold = min(human_threshold, auto_threshold)

    risk_at_auto, coverage_at_auto = _risk_coverage_at(auto_threshold)
    risk_at_human, coverage_at_human = _risk_coverage_at(human_threshold)

    justification = (
        f"Overall validation error rate: {overall_error_rate:.4f}. "
        f"Automatic AI Decision requires risk <= {auto_target:.4f} "
        f"({auto_risk_factor:.1f}x overall) -> threshold={auto_threshold:.4f} "
        f"(covers {coverage_at_auto:.1%} of validation samples at risk={risk_at_auto:.4f}). "
        f"Human Review requires risk <= {human_target:.4f} "
        f"({human_risk_factor:.1f}x overall) -> threshold={human_threshold:.4f} "
        f"(covers {coverage_at_human:.1%} at risk={risk_at_human:.4f}). "
        f"Below {human_threshold:.4f}: escalate to Senior Expert Review."
    )
    logger.info(justification)

    return {
        "auto_threshold": auto_threshold,
        "human_threshold": human_threshold,
        "overall_error_rate": overall_error_rate,
        "risk_at_auto": risk_at_auto,
        "coverage_at_auto": coverage_at_auto,
        "risk_at_human": risk_at_human,
        "coverage_at_human": coverage_at_human,
        "auto_risk_factor": auto_risk_factor,
        "human_risk_factor": human_risk_factor,
        "justification": justification,
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba_positive: np.ndarray,
    cost_false_approval: float,
    cost_false_rejection: float,
) -> dict[str, Any]:
    """Cost-minimizing classification threshold on ``P(Rejected)``.

    Replaces the arbitrary 0.5 midpoint with the threshold that actually
    minimizes total cost, given that a false approval and a false rejection
    do not cost the same (``loan_ai.human_ai.cost_model`` already prices this
    asymmetry for routing; this makes the same asymmetry explicit for the
    plain approve/reject classification threshold used to compute
    accuracy/precision/recall throughout this module).

    Every observed probability value on the *validation* set is scanned as a
    candidate cutoff (predict Rejected if ``p >= threshold``), exactly like
    :func:`discover_decision_thresholds` scans candidate confidence values,
    so the search never fits the threshold to the data it is later reported
    against.

    Args:
        y_true: Validation-set ground-truth labels (1 = should be Rejected).
        y_proba_positive: Validation-set ``P(y=1)`` (probability of Rejected).
        cost_false_approval: Cost of approving an application that should
            have been rejected.
        cost_false_rejection: Cost of rejecting an application that should
            have been approved.

    Returns:
        Dict with ``optimal_threshold``, ``optimal_total_cost``,
        ``naive_threshold`` (0.5), ``naive_total_cost``, and the two cost
        parameters used.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_proba_positive = np.asarray(y_proba_positive, dtype=float)
    candidates = np.unique(y_proba_positive)

    def _total_cost(threshold: float) -> float:
        y_pred = (y_proba_positive >= threshold).astype(float)
        false_approval = ((y_pred == 0) & (y_true == 1)).sum() * cost_false_approval
        false_rejection = ((y_pred == 1) & (y_true == 0)).sum() * cost_false_rejection
        return float(false_approval + false_rejection)

    costs = np.array([_total_cost(c) for c in candidates])
    best_index = int(np.argmin(costs))
    optimal_threshold = float(candidates[best_index])
    naive_total_cost = _total_cost(0.5)

    logger.info(
        "Optimal cost-minimizing threshold: %.4f (total cost %.2f vs. %.2f at naive 0.5)",
        optimal_threshold,
        costs[best_index],
        naive_total_cost,
    )

    return {
        "optimal_threshold": optimal_threshold,
        "optimal_total_cost": float(costs[best_index]),
        "naive_threshold": 0.5,
        "naive_total_cost": naive_total_cost,
        "cost_false_approval": cost_false_approval,
        "cost_false_rejection": cost_false_rejection,
    }


def find_uncertain_probability_band(
    bin_stats: pd.DataFrame, min_acceptable_accuracy: float
) -> dict[str, Any]:
    """The contiguous predicted-probability range where accuracy is unacceptable.

    Unlike a confidence-based cutoff (symmetric around 0.5 by construction),
    this is derived directly from binned ``P(Rejected)`` vs. accuracy (see
    ``loan_ai.uncertainty.plots.plot_probability_vs_accuracy``), so it can be
    asymmetric -- the model may be more reliable on one side of the decision
    boundary than the other.

    Args:
        bin_stats: Output of ``loan_ai.uncertainty.plots.bin_by_value`` on
            raw predicted probability (columns ``mean_value``, ``accuracy``).
        min_acceptable_accuracy: The accuracy floor a bin must reach to be
            considered safe for an automatic decision.

    Returns:
        Dict with ``lower``, ``upper`` (probability bounds of the
        low-accuracy zone, or ``None`` if every bin is acceptable) and the
        ``min_acceptable_accuracy`` threshold used.
    """
    below = bin_stats[bin_stats["accuracy"] < min_acceptable_accuracy]
    if below.empty:
        return {
            "lower": None,
            "upper": None,
            "min_acceptable_accuracy": min_acceptable_accuracy,
        }
    return {
        "lower": float(below["mean_value"].min()),
        "upper": float(below["mean_value"].max()),
        "min_acceptable_accuracy": min_acceptable_accuracy,
    }


def route_decision(
    confidence: np.ndarray, auto_threshold: float, human_threshold: float
) -> np.ndarray:
    """Label each sample with its decision route.

    Args:
        confidence: Confidence scores to route.
        auto_threshold: Cutoff for :data:`AUTOMATIC_DECISION`.
        human_threshold: Cutoff for :data:`HUMAN_REVIEW` (below it: senior expert).

    Returns:
        Array of route label strings, one per sample.
    """
    confidence = np.asarray(confidence, dtype=float)
    routes = np.full(confidence.shape, SENIOR_EXPERT_REVIEW, dtype=object)
    routes[confidence >= human_threshold] = HUMAN_REVIEW
    routes[confidence >= auto_threshold] = AUTOMATIC_DECISION
    return routes
