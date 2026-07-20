from __future__ import annotations

import pandas as pd

from loan_ai.feature_engineering.transformers import (
    ASSET_TO_LOAN_RATIO_COLUMN,
    DEBT_SERVICE_RATIO_COLUMN,
    DEPENDENTS_ADJUSTED_BURDEN_COLUMN,
    INCOME_PER_DEPENDENT_COLUMN,
    LOAN_TO_INCOME_RATIO_COLUMN,
    TOTAL_ASSETS_COLUMN,
    DomainRatioFeatureAdder,
)


def test_domain_ratio_feature_adder_computes_expected_values() -> None:
    df = pd.DataFrame(
        {
            "income_annum": [1000, 0],
            "loan_amount": [500, 200],
            "no_of_dependents": [0, 3],
            "residential_assets_value": [100, 10],
            "commercial_assets_value": [100, 10],
            "luxury_assets_value": [100, 10],
            "bank_asset_value": [100, 10],
        }
    )

    transformer = DomainRatioFeatureAdder()
    result = transformer.fit_transform(df)

    assert result.loc[0, TOTAL_ASSETS_COLUMN] == 400
    assert result.loc[0, LOAN_TO_INCOME_RATIO_COLUMN] == 0.5
    assert result.loc[0, ASSET_TO_LOAN_RATIO_COLUMN] == 400 / 500
    assert result.loc[0, INCOME_PER_DEPENDENT_COLUMN] == 1000 / 1  # 0 dependents -> household of 1
    assert result.loc[1, INCOME_PER_DEPENDENT_COLUMN] == 0 / 4  # 3 dependents -> household of 4

    # Row 1 has zero income -> ratio should be NaN, not raise or infinity.
    assert pd.isna(result.loc[1, LOAN_TO_INCOME_RATIO_COLUMN])


def test_domain_ratio_feature_adder_preserves_original_columns() -> None:
    df = pd.DataFrame({"income_annum": [1000], "loan_amount": [500]})

    result = DomainRatioFeatureAdder().fit_transform(df)

    assert "income_annum" in result.columns
    assert "loan_amount" in result.columns


def test_domain_ratio_feature_adder_extended_columns_off_by_default() -> None:
    df = pd.DataFrame(
        {
            "income_annum": [1000],
            "loan_amount": [500],
            "loan_term": [5],
            "no_of_dependents": [1],
        }
    )

    result = DomainRatioFeatureAdder().fit_transform(df)

    assert DEBT_SERVICE_RATIO_COLUMN not in result.columns
    assert DEPENDENTS_ADJUSTED_BURDEN_COLUMN not in result.columns


def test_domain_ratio_feature_adder_extended_columns_computed_when_enabled() -> None:
    df = pd.DataFrame(
        {
            "income_annum": [1000],
            "loan_amount": [500],
            "loan_term": [5],
            "no_of_dependents": [1],
        }
    )

    result = DomainRatioFeatureAdder(include_extended=True).fit_transform(df)

    assert result.loc[0, DEBT_SERVICE_RATIO_COLUMN] == (500 / 5) / 1000
    assert result.loc[0, DEPENDENTS_ADJUSTED_BURDEN_COLUMN] == (500 / 1000) * 2


def test_domain_ratio_feature_adder_extended_debt_service_zero_term_is_nan() -> None:
    df = pd.DataFrame(
        {
            "income_annum": [1000],
            "loan_amount": [500],
            "loan_term": [0],
            "no_of_dependents": [1],
        }
    )

    result = DomainRatioFeatureAdder(include_extended=True).fit_transform(df)

    assert pd.isna(result.loc[0, DEBT_SERVICE_RATIO_COLUMN])
