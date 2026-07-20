from __future__ import annotations

import pandas as pd
import pytest

from loan_ai.preprocessing.preprocessor import (
    clean_data,
    correct_dtypes,
    drop_rows_with_missing_target,
    remove_duplicate_rows,
    strip_string_columns,
)
from loan_ai.utils.exceptions import DataValidationError


def test_strip_string_columns() -> None:
    df = pd.DataFrame({"education": [" Graduate", "Not Graduate "]})

    result = strip_string_columns(df, ["education"])

    assert result["education"].tolist() == ["Graduate", "Not Graduate"]


def test_correct_dtypes_coerces_and_flags_bad_values() -> None:
    df = pd.DataFrame({"income_annum": ["1000", "not_a_number", "3000"]})

    result = correct_dtypes(df, ["income_annum"])

    assert pd.api.types.is_numeric_dtype(result["income_annum"])
    assert result["income_annum"].isna().sum() == 1


def test_remove_duplicate_rows_ignores_id() -> None:
    df = pd.DataFrame({"id": [1, 2], "value": [10, 10]})

    result = remove_duplicate_rows(df, id_column="id")

    assert len(result) == 1


def test_drop_rows_with_missing_target() -> None:
    df = pd.DataFrame({"loan_status": ["Approved", None, "Rejected"]})

    result = drop_rows_with_missing_target(df, "loan_status")

    assert len(result) == 2
    assert result["loan_status"].isna().sum() == 0


def test_drop_rows_with_missing_target_raises_if_column_absent() -> None:
    df = pd.DataFrame({"other": [1, 2]})

    with pytest.raises(DataValidationError):
        drop_rows_with_missing_target(df, "loan_status")


def test_clean_data_end_to_end(
    raw_dataframe: pd.DataFrame, numerical_columns, categorical_columns
) -> None:
    df_with_dupe = pd.concat([raw_dataframe, raw_dataframe.iloc[[0]]], ignore_index=True)
    # Different id, identical features -> should be detected as a duplicate.
    df_with_dupe.loc[len(df_with_dupe) - 1, "loan_id"] = 999

    cleaned, summary = clean_data(
        df_with_dupe,
        target_column="loan_status",
        id_column="loan_id",
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns,
    )

    assert summary["n_duplicates_removed"] == 1
    assert cleaned["education"].iloc[0] == "Graduate"
    assert cleaned["loan_status"].isna().sum() == 0
