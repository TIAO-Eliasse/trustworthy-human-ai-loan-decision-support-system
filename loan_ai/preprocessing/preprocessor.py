"""Reusable, composable data cleaning functions.

Design note: only *structural* cleaning happens here (whitespace, dtypes,
duplicates, unusable rows). Statistical imputation (filling missing numeric
values with a median, categorical values with a mode) is deliberately left
to the sklearn pipeline in ``preprocessing.pipeline``, because those
statistics must be learned from the training split only — computing them
here, before the train/val/test split exists, would leak information.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from loan_ai.utils.exceptions import DataValidationError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


def strip_string_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Strip leading/trailing whitespace from string values in given columns.

    Args:
        df: Input dataset.
        columns: Columns to clean (typically categorical + target columns).

    Returns:
        A new DataFrame with whitespace-stripped values in ``columns``.
    """
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    return df


def correct_dtypes(df: pd.DataFrame, numerical_columns: list[str]) -> pd.DataFrame:
    """Coerce numerical columns to a numeric dtype.

    Values that cannot be parsed as numbers become ``NaN`` (and are surfaced
    by the missing-value checks downstream, rather than silently dropped).

    Args:
        df: Input dataset.
        numerical_columns: Columns expected to hold numeric values.

    Returns:
        A new DataFrame with corrected dtypes.
    """
    df = df.copy()
    for col in numerical_columns:
        if col not in df.columns:
            continue
        before_non_null = df[col].notna().sum()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        after_non_null = df[col].notna().sum()
        if after_non_null < before_non_null:
            logger.warning(
                "Column '%s': %d value(s) could not be parsed as numeric and became NaN",
                col,
                before_non_null - after_non_null,
            )
    return df


def remove_duplicate_rows(df: pd.DataFrame, id_column: str) -> pd.DataFrame:
    """Drop fully duplicated rows (by feature values, ignoring the id column).

    Args:
        df: Input dataset.
        id_column: Identifier column to exclude from the duplicate check.

    Returns:
        A new DataFrame with duplicate rows removed (first occurrence kept).
    """
    feature_cols = [c for c in df.columns if c != id_column]
    before = len(df)
    df = df.drop_duplicates(subset=feature_cols, keep="first").copy()
    n_dropped = before - len(df)
    if n_dropped:
        logger.warning("Removed %d duplicate row(s)", n_dropped)
    return df


def drop_rows_with_missing_target(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    """Drop rows where the target label itself is missing.

    A missing label cannot be imputed meaningfully for supervised learning,
    so such rows are removed rather than passed downstream.

    Args:
        df: Input dataset.
        target_column: Name of the target column.

    Returns:
        A new DataFrame with no missing target values.

    Raises:
        DataValidationError: If ``target_column`` is not present.
    """
    if target_column not in df.columns:
        raise DataValidationError(f"Target column '{target_column}' not found in dataset")

    before = len(df)
    df = df[df[target_column].notna()].copy()
    n_dropped = before - len(df)
    if n_dropped:
        logger.warning("Dropped %d row(s) with missing target value", n_dropped)
    return df


def clean_data(
    df: pd.DataFrame,
    target_column: str,
    id_column: str,
    numerical_columns: list[str],
    categorical_columns: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the full structural cleaning sequence to the raw dataset.

    Order: strip categorical/target strings -> correct numeric dtypes ->
    remove duplicate rows -> drop rows with a missing target.

    Args:
        df: The raw dataset (as returned by ``load_raw_data``).
        target_column: Name of the target column.
        id_column: Name of the identifier column.
        numerical_columns: Columns expected to hold numeric values.
        categorical_columns: Columns expected to hold categorical strings.

    Returns:
        A tuple of ``(cleaned_df, summary)`` where ``summary`` records how
        many rows were affected by each cleaning step, for the summary report.
    """
    n_initial = len(df)

    df = strip_string_columns(df, [*categorical_columns, target_column])
    df = correct_dtypes(df, numerical_columns)

    n_before_dedup = len(df)
    df = remove_duplicate_rows(df, id_column)
    n_duplicates_removed = n_before_dedup - len(df)

    n_before_target_drop = len(df)
    df = drop_rows_with_missing_target(df, target_column)
    n_missing_target_removed = n_before_target_drop - len(df)

    df = df.reset_index(drop=True)

    summary = {
        "n_rows_initial": n_initial,
        "n_rows_final": len(df),
        "n_duplicates_removed": n_duplicates_removed,
        "n_missing_target_removed": n_missing_target_removed,
    }
    logger.info("Cleaning complete: %s", summary)
    return df, summary
