from __future__ import annotations

import pandas as pd
import pytest

from loan_ai.utils.config import CounterfactualConfig
from loan_ai.xai.counterfactual import (
    _apply_change,
    _binary_search_minimal_change,
    generate_counterfactual,
)
from loan_ai.xai.explainer import LoanExplainer


@pytest.fixture
def cf_config() -> CounterfactualConfig:
    return CounterfactualConfig(
        actionable_features=[
            "income_annum",
            "loan_amount",
            "loan_term",
            "residential_assets_value",
            "commercial_assets_value",
            "luxury_assets_value",
            "bank_asset_value",
        ],
        target_probability_margin=0.05,
        max_relative_change=1.0,
        search_tolerance=0.01,
        max_search_iterations=30,
    )


def test_apply_change_increases_value_in_positive_direction(raw_applicant: dict) -> None:
    trial = _apply_change(raw_applicant, ["income_annum"], [1], relative_change=0.5)

    assert trial["income_annum"] == pytest.approx(raw_applicant["income_annum"] * 1.5)


def test_apply_change_decreases_value_in_negative_direction(raw_applicant: dict) -> None:
    trial = _apply_change(raw_applicant, ["loan_amount"], [-1], relative_change=0.2)

    assert trial["loan_amount"] == pytest.approx(raw_applicant["loan_amount"] * 0.8)


def test_apply_change_zero_value_uses_typical_scale_fallback(raw_applicant: dict) -> None:
    applicant = dict(raw_applicant)
    applicant["luxury_assets_value"] = 0.0

    trial = _apply_change(applicant, ["luxury_assets_value"], [1], relative_change=0.1)

    assert trial["luxury_assets_value"] > 0.0


def test_apply_change_loan_term_never_goes_below_minimum(raw_applicant: dict) -> None:
    applicant = dict(raw_applicant)
    applicant["loan_term"] = 1.0

    trial = _apply_change(applicant, ["loan_term"], [-1], relative_change=1.0)

    assert trial["loan_term"] >= 1.0


def test_binary_search_returns_best_effort_when_unachievable(
    loan_explainer: LoanExplainer, raw_applicant: dict, cf_config: CounterfactualConfig
) -> None:
    # An impossible target (>1.0) can never be reached.
    achieved, relative_change, trial, resulting_proba = _binary_search_minimal_change(
        loan_explainer, raw_applicant, ["income_annum"], target_proba_approve=1.5, config=cf_config
    )

    assert achieved is False
    assert relative_change == pytest.approx(cf_config.max_relative_change)
    assert 0.0 <= resulting_proba <= 1.0


def test_binary_search_achieves_trivial_target(
    loan_explainer: LoanExplainer, raw_applicant: dict, cf_config: CounterfactualConfig
) -> None:
    # A target at or below the current probability is trivially achievable
    # at relative_change=0.
    baseline_proba = 1 - loan_explainer.predict_proba_from_raw(pd.DataFrame([raw_applicant]))[0]

    achieved, relative_change, _trial, resulting_proba = _binary_search_minimal_change(
        loan_explainer, raw_applicant, ["income_annum"], target_proba_approve=0.0, config=cf_config
    )

    assert achieved is True
    assert resulting_proba >= 0.0
    assert relative_change >= 0.0
    assert baseline_proba >= 0.0  # sanity: baseline is a valid probability


def test_generate_counterfactual_returns_valid_structure(
    loan_explainer: LoanExplainer, raw_applicant: dict, cf_config: CounterfactualConfig
) -> None:
    result = generate_counterfactual(loan_explainer, raw_applicant, cf_config)

    assert isinstance(result.already_approved, bool)
    assert 0.0 <= result.original_proba_approve <= 1.0
    if result.already_approved:
        assert result.single_feature_options == []
    else:
        assert len(result.single_feature_options) == len(cf_config.actionable_features)
        for option in result.single_feature_options:
            assert option.features[0] in cf_config.actionable_features
            assert 0.0 <= option.resulting_proba_approve <= 1.0
