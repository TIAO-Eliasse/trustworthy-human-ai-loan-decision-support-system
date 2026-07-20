from __future__ import annotations

import pytest

from loan_ai.assistant.business_rules import BusinessRulesEngine, default_bank_policies
from loan_ai.utils.config import BankPolicyConfig


def test_unknown_metric_raises_at_construction() -> None:
    bad_policy = BankPolicyConfig(
        name="bad", description="bad", metric="not_a_real_metric", operator="min", threshold=1.0
    )

    with pytest.raises(ValueError, match="Unknown policy metric"):
        BusinessRulesEngine([bad_policy])


def test_min_operator_passes_above_threshold(raw_applicant: dict) -> None:
    engine = BusinessRulesEngine(
        [
            BankPolicyConfig(
                name="min income",
                description="",
                metric="income_annum",
                operator="min",
                threshold=1,
            )
        ]
    )

    evaluations = engine.evaluate(raw_applicant)

    assert evaluations[0].passed is True
    assert evaluations[0].metric_value == raw_applicant["income_annum"]


def test_max_operator_fails_above_threshold(raw_applicant: dict) -> None:
    engine = BusinessRulesEngine(
        [
            BankPolicyConfig(
                name="max loan", description="", metric="loan_amount", operator="max", threshold=1
            )
        ]
    )

    evaluations = engine.evaluate(raw_applicant)

    assert evaluations[0].passed is False


def test_collateral_coverage_ratio_computed_correctly(raw_applicant: dict) -> None:
    engine = BusinessRulesEngine(
        [
            BankPolicyConfig(
                name="coverage",
                description="",
                metric="collateral_coverage_ratio",
                operator="min",
                threshold=0.0,
            )
        ]
    )
    total_assets = (
        raw_applicant["residential_assets_value"]
        + raw_applicant["commercial_assets_value"]
        + raw_applicant["luxury_assets_value"]
        + raw_applicant["bank_asset_value"]
    )
    expected_ratio = total_assets / raw_applicant["loan_amount"]

    evaluations = engine.evaluate(raw_applicant)

    assert evaluations[0].metric_value == pytest.approx(expected_ratio)


def test_default_bank_policies_all_evaluate_without_error(raw_applicant: dict) -> None:
    engine = BusinessRulesEngine(default_bank_policies())

    evaluations = engine.evaluate(raw_applicant)

    assert len(evaluations) == len(default_bank_policies())
    assert all(isinstance(e.passed, bool) for e in evaluations)
