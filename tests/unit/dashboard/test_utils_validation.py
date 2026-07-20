from __future__ import annotations

from loan_ai.dashboard.utils import validate_raw_applicant
from loan_ai.xai.explainer import RAW_INPUT_COLUMNS


def _valid_applicant() -> dict:
    return {
        "no_of_dependents": 2,
        "income_annum": 5_000_000,
        "loan_amount": 15_000_000,
        "loan_term": 10,
        "residential_assets_value": 4_000_000,
        "commercial_assets_value": 2_000_000,
        "luxury_assets_value": 1_000_000,
        "bank_asset_value": 3_000_000,
        "education": "Graduate",
        "self_employed": "No",
    }


def test_validate_raw_applicant_accepts_a_complete_valid_record() -> None:
    assert validate_raw_applicant(_valid_applicant()) == []


def test_validate_raw_applicant_flags_missing_fields() -> None:
    applicant = _valid_applicant()
    del applicant["loan_term"]

    errors = validate_raw_applicant(applicant)

    assert len(errors) == 1
    assert "loan_term" in errors[0]


def test_validate_raw_applicant_flags_non_positive_income() -> None:
    applicant = _valid_applicant()
    applicant["income_annum"] = 0

    errors = validate_raw_applicant(applicant)

    assert any("income" in e.lower() for e in errors)


def test_validate_raw_applicant_flags_non_positive_loan_amount() -> None:
    applicant = _valid_applicant()
    applicant["loan_amount"] = -1

    errors = validate_raw_applicant(applicant)

    assert any("loan amount" in e.lower() for e in errors)


def test_valid_applicant_fixture_covers_every_raw_input_column() -> None:
    assert set(_valid_applicant().keys()) == set(RAW_INPUT_COLUMNS)
