from __future__ import annotations

import pytest

from loan_ai.xai.explainer import LoanExplainer
from loan_ai.xai.what_if import simulate


def test_simulate_rejects_unknown_override_field(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    with pytest.raises(ValueError, match="Unknown field"):
        simulate(loan_explainer, raw_applicant, overrides={"cibil_score": 800})


def test_simulate_recomputes_everything_after_override(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    result = simulate(
        loan_explainer, raw_applicant, overrides={"income_annum": raw_applicant["income_annum"] * 3}
    )

    assert result.overrides == {"income_annum": raw_applicant["income_annum"] * 3}
    assert result.proba_approve_delta == pytest.approx(
        result.modified.proba_approve - result.baseline.proba_approve
    )
    assert result.trust_score_delta == pytest.approx(
        result.modified.trust_score - result.baseline.trust_score
    )
    assert result.uncertainty_score_delta == pytest.approx(
        result.modified.uncertainty_score - result.baseline.uncertainty_score
    )


def test_simulate_with_no_overrides_gives_zero_deltas(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    result = simulate(loan_explainer, raw_applicant, overrides={})

    assert result.proba_approve_delta == pytest.approx(0.0, abs=1e-9)
    assert result.trust_score_delta == pytest.approx(0.0, abs=1e-9)
    assert result.uncertainty_score_delta == pytest.approx(0.0, abs=1e-9)


def test_simulate_supports_categorical_override(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    result = simulate(loan_explainer, raw_applicant, overrides={"self_employed": "Yes"})

    assert result.modified.X_processed is not None
