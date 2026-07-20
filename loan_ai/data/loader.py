"""Safe loading of the raw loan approval dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from loan_ai.utils.exceptions import DataLoadError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Load the raw loan approval CSV file.

    Only structural normalization is applied here (whitespace-stripped
    column names) — cell values are left untouched so the validator can
    report data-quality issues on data that faithfully reflects the source
    file. Cleaning of cell values happens later in ``preprocessing``.

    Args:
        path: Path to the raw CSV file.

    Returns:
        The raw dataset as a DataFrame, with stripped column names.

    Raises:
        DataLoadError: If the file does not exist, is empty, or cannot be
            parsed as CSV.
    """
    path = Path(path)
    if not path.exists():
        raise DataLoadError(f"Raw data file not found: {path}")
    if not path.is_file():
        raise DataLoadError(f"Raw data path is not a file: {path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise DataLoadError(f"Raw data file is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise DataLoadError(f"Could not parse CSV file {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DataLoadError(f"Encoding error while reading {path}: {exc}") from exc
    except OSError as exc:
        raise DataLoadError(f"OS error while reading {path}: {exc}") from exc

    if df.empty:
        raise DataLoadError(f"Raw data file contains no rows: {path}")

    original_columns = list(df.columns)
    df.columns = [str(col).strip() for col in df.columns]
    stripped = [c for c, s in zip(original_columns, df.columns, strict=True) if c != s]
    if stripped:
        logger.warning("Stripped whitespace from %d column name(s): %s", len(stripped), stripped)

    logger.info("Loaded raw dataset from %s: shape=%s", path, df.shape)
    return df


def display_basic_info(df: pd.DataFrame) -> dict[str, Any]:
    """Compute and log basic information about a dataset.

    Args:
        df: The DataFrame to describe.

    Returns:
        A dictionary with shape, column dtypes, memory usage, and missing
        value counts — useful both for logging and for embedding in the
        summary report.
    """
    info: dict[str, Any] = {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "memory_usage_bytes": int(df.memory_usage(deep=True).sum()),
        "missing_values_per_column": {
            col: int(count) for col, count in df.isna().sum().items()
        },
    }

    logger.info(
        "Dataset info: %d rows x %d columns, %.2f KB",
        info["n_rows"],
        info["n_columns"],
        info["memory_usage_bytes"] / 1024,
    )
    return info
