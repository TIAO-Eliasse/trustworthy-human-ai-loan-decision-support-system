"""Stratified train / validation / test splitting."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from loan_ai.utils.exceptions import DataSplitError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


def split_data(
    df: pd.DataFrame,
    target_column: str,
    train_size: float,
    val_size: float,
    test_size: float,
    seed: int,
    stratify: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a dataset into stratified train / validation / test partitions.

    Splitting happens in two stages: first train vs. (val+test), then the
    remainder is split into val vs. test. Both stages stratify on the target
    column (when ``stratify=True``) so class proportions are preserved in
    every split — important given the class imbalance in loan approval data.

    Args:
        df: The full cleaned dataset.
        target_column: Name of the target column to stratify on.
        train_size: Fraction of rows assigned to the training split.
        val_size: Fraction of rows assigned to the validation split.
        test_size: Fraction of rows assigned to the test split.
        seed: Random seed for reproducible splitting.
        stratify: Whether to stratify by ``target_column``.

    Returns:
        A ``(train_df, val_df, test_df)`` tuple of DataFrames with the
        original index preserved.

    Raises:
        DataSplitError: If ``target_column`` is missing, or if any split
            would be empty, or if a class has too few members to stratify.
    """
    if target_column not in df.columns:
        raise DataSplitError(f"Target column '{target_column}' not found in dataset")

    if abs((train_size + val_size + test_size) - 1.0) > 1e-6:
        raise DataSplitError(
            f"train_size + val_size + test_size must sum to 1.0, "
            f"got {train_size + val_size + test_size}"
        )

    stratify_col = df[target_column] if stratify else None

    try:
        train_df, remainder_df = train_test_split(
            df,
            train_size=train_size,
            random_state=seed,
            stratify=stratify_col,
        )
    except ValueError as exc:
        raise DataSplitError(f"Train/remainder split failed: {exc}") from exc

    relative_val_size = val_size / (val_size + test_size)
    remainder_stratify = remainder_df[target_column] if stratify else None

    try:
        val_df, test_df = train_test_split(
            remainder_df,
            train_size=relative_val_size,
            random_state=seed,
            stratify=remainder_stratify,
        )
    except ValueError as exc:
        raise DataSplitError(f"Validation/test split failed: {exc}") from exc

    for name, split_df in (("train", train_df), ("validation", val_df), ("test", test_df)):
        if split_df.empty:
            raise DataSplitError(f"Resulting {name} split is empty")

    logger.info(
        "Split dataset (n=%d) into train=%d, val=%d, test=%d",
        len(df),
        len(train_df),
        len(val_df),
        len(test_df),
    )
    return train_df, val_df, test_df
