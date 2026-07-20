from __future__ import annotations

import pytest

from loan_ai.xai.explainer import LoanExplainer
from loan_ai.xai.local_explanations import explain_local, humanize_feature_name


def test_humanize_feature_name_uses_mapping_for_known_features() -> None:
    assert humanize_feature_name("numeric__income_annum") == "annual income"
    assert humanize_feature_name("categorical__self_employed_Yes") == "self-employment status"


def test_humanize_feature_name_falls_back_for_unknown_features() -> None:
    assert humanize_feature_name("numeric__some_new_feature") == "some new feature"


def test_explain_local_contributions_sum_matches_shap(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    local = explain_local(loan_explainer, raw_applicant, top_k=5)

    # contribution_to_approval = -shap_value, so summing it back should
    # match -(P(Rejected) - base_value_reject).
    total_contribution = local.contributions["contribution_to_approval"].sum()
    expected = -(local.proba_reject - local.base_value_reject)
    assert total_contribution == pytest.approx(expected, abs=1e-6)


def test_explain_local_top_features_are_correctly_signed(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    local = explain_local(loan_explainer, raw_applicant, top_k=5)

    assert all(f.contribution_to_approval > 0 for f in local.top_positive_features)
    assert all(f.contribution_to_approval < 0 for f in local.top_negative_features)
    assert len(local.top_positive_features) <= 5
    assert len(local.top_negative_features) <= 5


def test_explain_local_prediction_matches_probability(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    local = explain_local(loan_explainer, raw_applicant)

    if local.proba_reject >= 0.5:
        assert local.prediction == "Rejected"
    else:
        assert local.prediction == "Approved"
