from __future__ import annotations

import pandas as pd

from loan_ai.xai.counterfactual import CounterfactualOption, CounterfactualResult
from loan_ai.xai.local_explanations import FeatureContribution, LocalExplanation
from loan_ai.xai.natural_language import (
    confidence_band,
    format_feature_list,
    generate_local_explanation_text,
)


def test_confidence_band_boundaries() -> None:
    assert confidence_band(0.9) == "very high"
    assert confidence_band(0.7) == "high"
    assert confidence_band(0.55) == "moderate"
    assert confidence_band(0.4) == "low"
    assert confidence_band(0.1) == "very low"


def test_format_feature_list_joins_with_oxford_and() -> None:
    features = [
        FeatureContribution("f1", "annual income", 0.5, 1.0),
        FeatureContribution("f2", "loan amount", -0.3, 2.0),
        FeatureContribution("f3", "loan term", 0.1, 3.0),
    ]
    assert format_feature_list(features) == "annual income, loan amount, and loan term"
    assert format_feature_list(features[:1]) == "annual income"
    assert format_feature_list([]) == ""


def _make_local(prediction: str, proba_approve: float) -> LocalExplanation:
    positive = [FeatureContribution("numeric__income_annum", "annual income", 0.4, 1.0)]
    negative = [FeatureContribution("numeric__loan_amount", "loan amount", -0.3, 2.0)]
    return LocalExplanation(
        prediction=prediction,
        proba_approve=proba_approve,
        proba_reject=1 - proba_approve,
        confidence=max(proba_approve, 1 - proba_approve),
        uncertainty_score=0.2,
        trust_score=0.8,
        base_value_reject=0.5,
        contributions=pd.DataFrame(),
        top_positive_features=positive,
        top_negative_features=negative,
    )


def test_generate_local_explanation_text_for_approval() -> None:
    local = _make_local("Approved", 0.9)

    text = generate_local_explanation_text(local)

    assert "approved" in text
    assert "annual income" in text
    assert "trust score" in text


def test_generate_local_explanation_text_for_rejection_includes_counterfactual() -> None:
    local = _make_local("Rejected", 0.2)
    counterfactual = CounterfactualResult(
        already_approved=False,
        original_proba_approve=0.2,
        target_proba_approve=0.55,
        single_feature_options=[
            CounterfactualOption(
                features=["income_annum"],
                display_names=["annual income"],
                directions=["increase"],
                original_values=[5_000_000],
                suggested_values=[6_000_000],
                relative_change=0.2,
                resulting_proba_approve=0.6,
                achieved=True,
            )
        ],
        combined_option=None,
    )

    text = generate_local_explanation_text(local, counterfactual)

    assert "rejected" in text
    assert "increase" in text
    assert "annual income" in text
    assert "60.0%" in text or "60.0" in text


def test_generate_local_explanation_text_notes_unachievable_recourse() -> None:
    local = _make_local("Rejected", 0.1)
    counterfactual = CounterfactualResult(
        already_approved=False,
        original_proba_approve=0.1,
        target_proba_approve=0.55,
        single_feature_options=[
            CounterfactualOption(
                features=["income_annum"],
                display_names=["annual income"],
                directions=["increase"],
                original_values=[5_000_000],
                suggested_values=[10_000_000],
                relative_change=1.0,
                resulting_proba_approve=0.3,
                achieved=False,
            )
        ],
        combined_option=None,
    )

    text = generate_local_explanation_text(local, counterfactual)

    assert "human reviewer" in text
