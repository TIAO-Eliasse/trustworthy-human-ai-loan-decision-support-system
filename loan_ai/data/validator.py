"""Automated data quality validation for the raw loan approval dataset.

Produces a single JSON-serializable validation report covering: missing
values, duplicated rows, dtype consistency, invalid categorical/target
values, impossible numerical values, and target class distribution.

The report is diagnostic, not corrective — nothing here mutates the
DataFrame. Fixing issues is the responsibility of ``preprocessing``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from loan_ai.utils.config import AppConfig
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


def check_missing_values(df: pd.DataFrame) -> dict[str, Any]:
    """Count and percentage of missing values per column."""
    counts = df.isna().sum()
    percentages = (counts / len(df) * 100).round(3)
    return {
        "total_missing_cells": int(counts.sum()),
        "per_column": {
            col: {"count": int(counts[col]), "percentage": float(percentages[col])}
            for col in df.columns
            if counts[col] > 0
        },
    }


def check_duplicates(df: pd.DataFrame, id_column: str) -> dict[str, Any]:
    """Count fully duplicated rows, ignoring the identifier column.

    The identifier column is excluded because it is unique by construction,
    so including it would always hide feature-level duplicates.
    """
    feature_cols = [c for c in df.columns if c != id_column]
    duplicate_mask = df.duplicated(subset=feature_cols, keep="first")
    return {
        "n_duplicate_rows": int(duplicate_mask.sum()),
        "duplicate_row_indices": df.index[duplicate_mask].tolist()[:100],
    }


def check_dtypes(df: pd.DataFrame, numerical_columns: list[str]) -> dict[str, Any]:
    """Flag numerical columns that are not stored as a numeric dtype."""
    issues = {}
    for col in numerical_columns:
        if col not in df.columns:
            issues[col] = "column missing from dataset"
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            issues[col] = f"expected numeric dtype, found {df[col].dtype}"
    return {"n_issues": len(issues), "issues": issues}


def check_categorical_values(
    df: pd.DataFrame, allowed_values: dict[str, list[str]]
) -> dict[str, Any]:
    """Check categorical columns for values outside the allowed set.

    Distinguishes two kinds of problems:
      - ``whitespace_variants``: raw value matches an allowed value once
        stripped (e.g. ``" Graduate"`` vs ``"Graduate"``) — fixable by cleaning.
      - ``invalid_values``: raw value does not match any allowed value even
        after stripping — a genuine data quality problem.
    """
    report: dict[str, Any] = {}
    for col, allowed in allowed_values.items():
        if col not in df.columns:
            report[col] = {"error": "column missing from dataset"}
            continue
        raw_values = df[col].dropna().unique().tolist()
        stripped_allowed = {v.strip() for v in allowed}
        whitespace_variants = [
            v for v in raw_values if v != v.strip() and v.strip() in stripped_allowed
        ]
        invalid_values = [
            v for v in raw_values if v.strip() not in stripped_allowed
        ]
        report[col] = {
            "unique_raw_values": raw_values,
            "whitespace_variants": whitespace_variants,
            "invalid_values": invalid_values,
        }
    return report


def check_numerical_ranges(
    df: pd.DataFrame, ranges: dict[str, list[float | None]]
) -> dict[str, Any]:
    """Flag numerical values falling outside a plausible/allowed range."""
    report: dict[str, Any] = {}
    for col, (low, high) in ranges.items():
        if col not in df.columns:
            report[col] = {"error": "column missing from dataset"}
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        below = series < low if low is not None else pd.Series(False, index=series.index)
        above = series > high if high is not None else pd.Series(False, index=series.index)
        out_of_range = below | above
        report[col] = {
            "allowed_range": [low, high],
            "n_out_of_range": int(out_of_range.sum()),
            "example_indices": df.index[out_of_range].tolist()[:20],
        }
    return report


def check_target_distribution(df: pd.DataFrame, target_column: str) -> dict[str, Any]:
    """Compute class counts, proportions, and an imbalance ratio for the target."""
    if target_column not in df.columns:
        return {"error": f"target column '{target_column}' missing from dataset"}

    counts = df[target_column].astype(str).str.strip().value_counts()
    proportions = (counts / counts.sum()).round(4)
    imbalance_ratio = float(counts.max() / counts.min()) if counts.min() > 0 else float("inf")
    return {
        "class_counts": counts.to_dict(),
        "class_proportions": proportions.to_dict(),
        "imbalance_ratio": imbalance_ratio,
    }


def generate_validation_report(df: pd.DataFrame, config: AppConfig) -> dict[str, Any]:
    """Run all validation checks and assemble a single report.

    Args:
        df: The raw (unmodified) dataset, as returned by ``load_raw_data``.
        config: The validated application configuration.

    Returns:
        A JSON-serializable dictionary summarizing every check.
    """
    logger.info("Running data validation checks...")

    report: dict[str, Any] = {
        "dataset_shape": {"n_rows": df.shape[0], "n_columns": df.shape[1]},
        "missing_values": check_missing_values(df),
        "duplicates": check_duplicates(df, config.data.id_column),
        "dtype_consistency": check_dtypes(df, config.columns.numerical),
        "categorical_values": check_categorical_values(
            df, config.validation.allowed_categorical_values
        ),
        "target_values": check_categorical_values(
            df, {config.data.target_column: config.validation.allowed_target_values}
        ),
        "numerical_ranges": check_numerical_ranges(df, config.validation.numerical_ranges),
        "target_distribution": check_target_distribution(df, config.data.target_column),
    }

    hard_failures = []
    if report["duplicates"]["n_duplicate_rows"] > 0:
        hard_failures.append("duplicate_rows_present")
    if report["dtype_consistency"]["n_issues"] > 0:
        hard_failures.append("dtype_inconsistencies_present")
    for col, col_report in report["categorical_values"].items():
        if col_report.get("invalid_values"):
            hard_failures.append(f"invalid_categorical_values_in_{col}")
    for col, col_report in report["numerical_ranges"].items():
        if col_report.get("n_out_of_range", 0) > 0:
            hard_failures.append(f"out_of_range_values_in_{col}")

    report["is_valid"] = len(hard_failures) == 0
    report["hard_failures"] = hard_failures

    logger.info(
        "Validation complete: is_valid=%s, hard_failures=%s",
        report["is_valid"],
        hard_failures,
    )
    return report


def save_validation_report(report: dict[str, Any], path: str | Path) -> None:
    """Serialize the validation report to a JSON file.

    Args:
        report: The report produced by ``generate_validation_report``.
        path: Destination path for the JSON file. Parent directories are
            created if missing.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    logger.info("Validation report saved to %s", path)
