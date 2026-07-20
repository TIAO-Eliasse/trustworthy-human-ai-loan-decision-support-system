"""Exploratory data summary statistics (numeric, categorical, target)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from loan_ai.utils.config import AppConfig
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


def summarize_numerical(df: pd.DataFrame, numerical_columns: list[str]) -> dict[str, Any]:
    """Descriptive statistics (count, mean, std, quartiles, skew) for numeric columns."""
    columns = [c for c in numerical_columns if c in df.columns]
    stats = df[columns].describe().T
    stats["skew"] = df[columns].skew()
    return stats.round(4).to_dict(orient="index")


def summarize_categorical(df: pd.DataFrame, categorical_columns: list[str]) -> dict[str, Any]:
    """Value counts and proportions for categorical columns."""
    summary: dict[str, Any] = {}
    for col in categorical_columns:
        if col not in df.columns:
            continue
        counts = df[col].astype(str).str.strip().value_counts()
        proportions = (counts / counts.sum()).round(4)
        summary[col] = {
            "n_unique": int(df[col].nunique()),
            "counts": counts.to_dict(),
            "proportions": proportions.to_dict(),
        }
    return summary


def summarize_target(df: pd.DataFrame, target_column: str) -> dict[str, Any]:
    """Class counts and proportions for the target variable."""
    counts = df[target_column].astype(str).str.strip().value_counts()
    proportions = (counts / counts.sum()).round(4)
    return {"counts": counts.to_dict(), "proportions": proportions.to_dict()}


def compute_correlation_matrix(df: pd.DataFrame, numerical_columns: list[str]) -> dict[str, Any]:
    """Pearson correlation matrix among numerical columns."""
    columns = [c for c in numerical_columns if c in df.columns]
    return df[columns].corr(numeric_only=True).round(4).to_dict()


def generate_summary_report(df: pd.DataFrame, config: AppConfig) -> dict[str, Any]:
    """Assemble the full exploratory data summary report.

    Args:
        df: The cleaned dataset.
        config: The validated application configuration.

    Returns:
        A JSON-serializable dictionary with numerical/categorical/target
        summaries and the numeric correlation matrix.
    """
    logger.info("Generating exploratory data summary...")
    report = {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "numerical_summary": summarize_numerical(df, config.columns.numerical),
        "categorical_summary": summarize_categorical(df, config.columns.categorical),
        "target_summary": summarize_target(df, config.data.target_column),
        "correlation_matrix": compute_correlation_matrix(df, config.columns.numerical),
    }
    logger.info("Summary report generated.")
    return report


def save_summary_report(report: dict[str, Any], path: str | Path) -> None:
    """Serialize the summary report to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    logger.info("Summary report saved to %s", path)
