from __future__ import annotations

import numpy as np
import pytest

from loan_ai.human_ai.routing_rules import (
    HUMAN_REVIEW_FLOOR,
    NO_ESCALATION,
    apply_business_rules,
    rule_calibration_quality_gate,
    rule_disagreement_ceiling,
    rule_high_exposure,
    rule_uncertainty_ceiling,
)
from loan_ai.utils.config import BusinessRulesConfig


@pytest.fixture
def business_config() -> BusinessRulesConfig:
    return BusinessRulesConfig(
        max_auto_uncertainty=0.35,
        max_auto_voting_disagreement=0.15,
        high_exposure_quantile=0.9,
        max_auto_ece=0.15,
    )


def test_rule_uncertainty_ceiling_escalates_above_threshold(
    business_config: BusinessRulesConfig,
) -> None:
    result = rule_uncertainty_ceiling(np.array([0.1, 0.5]), business_config)

    assert result[0] == NO_ESCALATION
    assert result[1] == HUMAN_REVIEW_FLOOR


def test_rule_disagreement_ceiling_escalates_above_threshold(
    business_config: BusinessRulesConfig,
) -> None:
    result = rule_disagreement_ceiling(np.array([0.05, 0.4]), business_config)

    assert result[0] == NO_ESCALATION
    assert result[1] == HUMAN_REVIEW_FLOOR


def test_rule_high_exposure_escalates_above_threshold() -> None:
    result = rule_high_exposure(np.array([1.0, 5.0]), exposure_threshold=3.0)

    assert result[0] == NO_ESCALATION
    assert result[1] == HUMAN_REVIEW_FLOOR


def test_rule_calibration_quality_gate_floors_everything_when_ece_too_high(
    business_config: BusinessRulesConfig,
) -> None:
    below = rule_calibration_quality_gate(ece=0.05, config=business_config, n=3)
    above = rule_calibration_quality_gate(ece=0.5, config=business_config, n=3)

    assert (below == NO_ESCALATION).all()
    assert (above == HUMAN_REVIEW_FLOOR).all()


def test_apply_business_rules_combines_with_max(business_config: BusinessRulesConfig) -> None:
    # One sample triggers nothing, one triggers only high_exposure.
    result = apply_business_rules(
        uncertainty_score=np.array([0.1, 0.1]),
        voting_disagreement=np.array([0.05, 0.05]),
        loan_amount=np.array([1.0, 10.0]),
        exposure_threshold=5.0,
        ece=0.05,
        config=business_config,
    )

    assert result.floor[0] == NO_ESCALATION
    assert result.floor[1] == HUMAN_REVIEW_FLOOR
    assert not result.triggered["high_exposure"][0]
    assert result.triggered["high_exposure"][1]
    assert not result.triggered["calibration_quality_gate"].any()


def test_apply_business_rules_strictest_rule_wins(business_config: BusinessRulesConfig) -> None:
    # Sample triggers both uncertainty ceiling and the global calibration gate;
    # both only produce HUMAN_REVIEW_FLOOR, so the combined floor stays at 1.
    result = apply_business_rules(
        uncertainty_score=np.array([0.9]),
        voting_disagreement=np.array([0.4]),
        loan_amount=np.array([1.0]),
        exposure_threshold=100.0,
        ece=0.9,
        config=business_config,
    )

    assert result.floor[0] == HUMAN_REVIEW_FLOOR
