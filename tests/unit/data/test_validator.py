from __future__ import annotations

import pandas as pd

from loan_ai.data.validator import (
    check_categorical_values,
    check_duplicates,
    check_missing_values,
    check_numerical_ranges,
    check_target_distribution,
)


def test_check_missing_values_detects_nans() -> None:
    df = pd.DataFrame({"a": [1, None, 3], "b": [1, 2, 3]})

    report = check_missing_values(df)

    assert report["total_missing_cells"] == 1
    assert report["per_column"]["a"]["count"] == 1
    assert "b" not in report["per_column"]


def test_check_duplicates_ignores_id_column() -> None:
    df = pd.DataFrame({"id": [1, 2], "value": [10, 10]})

    report = check_duplicates(df, id_column="id")

    assert report["n_duplicate_rows"] == 1


def test_check_categorical_values_flags_whitespace_and_invalid() -> None:
    df = pd.DataFrame({"education": [" Graduate", "Not Graduate", " Doctorate"]})

    report = check_categorical_values(df, {"education": ["Graduate", "Not Graduate"]})

    assert " Graduate" in report["education"]["whitespace_variants"]
    assert " Doctorate" in report["education"]["invalid_values"]


def test_check_numerical_ranges_detects_out_of_range() -> None:
    df = pd.DataFrame({"cibil_score": [100, 500, 950]})

    report = check_numerical_ranges(df, {"cibil_score": [300, 900]})

    assert report["cibil_score"]["n_out_of_range"] == 2


def test_check_target_distribution() -> None:
    df = pd.DataFrame({"loan_status": [" Approved", " Rejected", " Rejected"]})

    report = check_target_distribution(df, "loan_status")

    assert report["class_counts"]["Rejected"] == 2
    assert report["class_counts"]["Approved"] == 1
