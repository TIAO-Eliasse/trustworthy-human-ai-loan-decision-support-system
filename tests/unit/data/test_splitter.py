from __future__ import annotations

import pandas as pd
import pytest

from loan_ai.data.splitter import split_data
from loan_ai.utils.exceptions import DataSplitError


def _balanced_df(n_per_class: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feature": list(range(n_per_class * 2)),
            "loan_status": ["Approved"] * n_per_class + ["Rejected"] * n_per_class,
        }
    )


def test_split_data_proportions_and_no_overlap() -> None:
    df = _balanced_df(50)

    train_df, val_df, test_df = split_data(
        df, target_column="loan_status", train_size=0.7, val_size=0.15, test_size=0.15, seed=42
    )

    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    train_idx, val_idx, test_idx = set(train_df.index), set(val_df.index), set(test_df.index)
    assert not (train_idx & val_idx)
    assert not (train_idx & test_idx)
    assert not (val_idx & test_idx)


def test_split_data_is_stratified() -> None:
    df = _balanced_df(100)

    train_df, val_df, test_df = split_data(
        df, target_column="loan_status", train_size=0.7, val_size=0.15, test_size=0.15, seed=42
    )

    for split_df in (train_df, val_df, test_df):
        proportions = split_df["loan_status"].value_counts(normalize=True)
        assert abs(proportions["Approved"] - 0.5) < 0.1


def test_split_data_reproducible_with_same_seed() -> None:
    df = _balanced_df(50)

    train_a, _, _ = split_data(
        df, target_column="loan_status", train_size=0.7, val_size=0.15, test_size=0.15, seed=7
    )
    train_b, _, _ = split_data(
        df, target_column="loan_status", train_size=0.7, val_size=0.15, test_size=0.15, seed=7
    )

    assert list(train_a.index) == list(train_b.index)


def test_split_data_missing_target_raises() -> None:
    df = pd.DataFrame({"feature": [1, 2, 3]})

    with pytest.raises(DataSplitError):
        split_data(
            df, target_column="loan_status", train_size=0.7, val_size=0.15, test_size=0.15, seed=42
        )


def test_split_data_invalid_sizes_raise() -> None:
    df = _balanced_df(10)

    with pytest.raises(DataSplitError):
        split_data(
            df, target_column="loan_status", train_size=0.5, val_size=0.3, test_size=0.3, seed=42
        )
