from __future__ import annotations

import pandas as pd
import pytest

from loan_ai.feature_engineering.features import (
    compute_target_correlation,
    drop_highly_correlated_features,
    select_by_target_correlation,
    select_high_variance_features,
)


def test_select_high_variance_features_drops_constant_column() -> None:
    df = pd.DataFrame({"a": [1, 2, 3, 4], "constant": [5, 5, 5, 5]})

    kept = select_high_variance_features(df, ["a", "constant"])

    assert kept == ["a"]


def test_drop_highly_correlated_features_keeps_first_of_pair() -> None:
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [2, 4, 6, 8, 10], "c": [5, 1, 4, 2, 3]})

    kept = drop_highly_correlated_features(df, ["a", "b", "c"], threshold=0.9)

    assert "a" in kept
    assert "b" not in kept  # perfectly correlated with a
    assert "c" in kept


def test_compute_target_correlation_ranks_by_absolute_strength() -> None:
    target = pd.Series([0, 0, 1, 1, 0, 1])
    df = pd.DataFrame(
        {
            "strong_positive": [1, 2, 8, 9, 3, 10],
            "strong_negative": [10, 9, 2, 1, 8, 0],
            "noise": [5, 3, 5, 4, 5, 3],
        }
    )

    correlations = compute_target_correlation(df, list(df.columns), target)

    assert list(correlations.index[:2]) == ["strong_negative", "strong_positive"]
    assert correlations["strong_positive"] > 0
    assert correlations["strong_negative"] < 0


def test_compute_target_correlation_detects_perfect_leak() -> None:
    target = pd.Series([0, 1, 0, 1, 1, 0])
    df = pd.DataFrame({"leaked_target": target.to_numpy(), "unrelated": [1, 1, 2, 2, 3, 3]})

    correlations = compute_target_correlation(df, list(df.columns), target)

    assert abs(correlations["leaked_target"]) == pytest.approx(1.0)


def test_select_by_target_correlation_drops_weak_features() -> None:
    target = pd.Series([0, 0, 1, 1, 0, 1, 0, 1])
    df = pd.DataFrame(
        {
            "predictive": [1, 2, 8, 9, 3, 10, 2, 9],
            "pure_noise": [5, 5, 5, 5, 5, 5, 5, 5],  # constant -> NaN correlation, dropped
        }
    )

    kept = select_by_target_correlation(df, list(df.columns), target, threshold=0.5)

    assert kept == ["predictive"]
