from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from loan_ai.xai.explainer import RAW_INPUT_COLUMNS, LoanExplainer


def test_transform_raw_produces_named_processed_columns(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    raw_df = pd.DataFrame([raw_applicant])

    X_processed = loan_explainer.transform_raw(raw_df)

    assert list(X_processed.columns) == loan_explainer.feature_names
    assert len(X_processed) == 1


def test_explain_returns_consistent_probabilities(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    raw_df = pd.DataFrame([raw_applicant])

    outputs = loan_explainer.explain(raw_df)

    assert outputs.proba_approve[0] == pytest.approx(1 - outputs.proba_reject[0])
    assert outputs.predicted_class[0] in (0, 1)
    assert outputs.predicted_label[0] in loan_explainer.target_classes
    assert 0.5 <= outputs.confidence[0] <= 1.0
    assert 0 <= outputs.uncertainty_score[0] <= 1
    assert 0 <= outputs.trust_score[0] <= 1


def test_predict_proba_from_raw_matches_explain(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    raw_df = pd.DataFrame([raw_applicant])

    fast_proba = loan_explainer.predict_proba_from_raw(raw_df)
    full_outputs = loan_explainer.explain(raw_df)

    assert fast_proba[0] == pytest.approx(full_outputs.proba_reject[0])


def test_shap_values_satisfy_local_accuracy(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    raw_df = pd.DataFrame([raw_applicant])
    X_processed = loan_explainer.transform_raw(raw_df)

    shap_values = loan_explainer.shap_values_for_positive_class(X_processed)
    base_value = loan_explainer.base_value_for_positive_class()
    proba_reject = loan_explainer.model.predict_proba(X_processed)[:, 1]

    assert shap_values.shape == (1, len(loan_explainer.feature_names))
    assert base_value + shap_values.sum(axis=1) == pytest.approx(proba_reject, abs=1e-6)


def test_trust_score_penalizes_disagreement_even_at_high_confidence() -> None:
    margin_confidence = np.array([1.0, 1.0])
    uncertainty_score = np.array([0.0, 1.0])

    trust = LoanExplainer._compute_trust_score(margin_confidence, uncertainty_score)

    assert trust[0] == pytest.approx(1.0)
    assert trust[1] == pytest.approx(0.5)


def test_raw_input_columns_match_what_transform_raw_needs(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    assert set(raw_applicant.keys()) == set(RAW_INPUT_COLUMNS)
