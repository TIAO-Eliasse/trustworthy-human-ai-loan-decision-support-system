"""Feature scaling and feature selection utilities.

Scaling is prepared here even though the first planned model (Random
Forest) is scale-invariant: future models in this project (logistic
regression, neural approaches, distance-based methods) do require it, and
building the scaling step now means switching models later never requires
touching the preprocessing pipeline again.
"""

from __future__ import annotations

import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler

from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


def build_numeric_scaler() -> StandardScaler:
    """Build the standard scaler used for numerical features.

    Returns:
        An unfitted ``StandardScaler`` instance.
    """
    return StandardScaler()


def select_high_variance_features(
    df: pd.DataFrame, columns: list[str], threshold: float = 0.0
) -> list[str]:
    """Return columns whose variance exceeds ``threshold``.

    A threshold of 0.0 (the default) only removes constant columns, which
    carry no predictive information for any model.

    Args:
        df: Input dataset.
        columns: Candidate numeric columns to evaluate.
        threshold: Minimum variance required to keep a column.

    Returns:
        The subset of ``columns`` that passed the variance threshold.
    """
    available = [c for c in columns if c in df.columns]
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(df[available].fillna(df[available].median()))
    kept = [c for c, keep in zip(available, selector.get_support(), strict=True) if keep]
    dropped = sorted(set(available) - set(kept))
    if dropped:
        logger.info("Dropped %d low-variance feature(s): %s", len(dropped), dropped)
    return kept


def drop_highly_correlated_features(
    df: pd.DataFrame, columns: list[str], threshold: float = 0.9
) -> list[str]:
    """Greedily drop one column from each pair of highly correlated columns.

    For each pair with |correlation| > threshold, the second column
    (in input order) is dropped, keeping the first. This is a simple,
    deterministic redundancy filter — not a substitute for a full
    importance-based selection, which belongs to the future Model
    Development module once a trained model is available.

    Args:
        df: Input dataset.
        columns: Candidate numeric columns to evaluate.
        threshold: Absolute correlation above which a column is considered redundant.

    Returns:
        The subset of ``columns`` retained after dropping redundant ones.
    """
    available = [c for c in columns if c in df.columns]
    corr = df[available].corr(numeric_only=True).abs()
    to_drop: set[str] = set()

    for i, col_i in enumerate(available):
        if col_i in to_drop:
            continue
        for col_j in available[i + 1 :]:
            if col_j in to_drop:
                continue
            if corr.loc[col_i, col_j] > threshold:
                to_drop.add(col_j)

    kept = [c for c in available if c not in to_drop]
    if to_drop:
        logger.info(
            "Dropped %d highly correlated feature(s) (threshold=%.2f): %s",
            len(to_drop),
            threshold,
            sorted(to_drop),
        )
    return kept


def compute_target_correlation(
    df: pd.DataFrame, columns: list[str], target: pd.Series
) -> pd.Series:
    """Compute each feature's Pearson correlation with a binary/numeric target.

    For a 0/1-encoded target this is the point-biserial correlation, a
    standard univariate screen for how strongly each individual feature
    relates to the outcome — this is also a useful data-leakage check: a
    genuinely leaked feature (a disguised copy of the target) would show a
    correlation at or near +/-1.0, which legitimate features should not.

    Args:
        df: Feature DataFrame.
        columns: Candidate feature columns to evaluate.
        target: The target variable, aligned by index with ``df``.

    Returns:
        A ``Series`` indexed by feature name, sorted by descending absolute
        correlation, with values in [-1, 1] (``NaN`` for constant columns).
    """
    available = [c for c in columns if c in df.columns]
    correlations = {col: df[col].corr(target) for col in available}
    series = pd.Series(correlations)
    return series.reindex(series.abs().sort_values(ascending=False).index)


def select_by_target_correlation(
    df: pd.DataFrame, columns: list[str], target: pd.Series, threshold: float = 0.02
) -> list[str]:
    """Keep only features whose absolute correlation with the target meets a threshold.

    A simple univariate filter method: fast and interpretable, but it only
    sees each feature in isolation, so it can discard a feature that is
    weakly correlated alone yet useful in combination with others (e.g. an
    interaction captured by a tree model). Use it as a documented,
    reproducible screening step, not as the sole basis for a model's final
    feature set.

    Args:
        df: Feature DataFrame.
        columns: Candidate feature columns to evaluate.
        target: The target variable, aligned by index with ``df``.
        threshold: Minimum absolute correlation required to keep a feature.

    Returns:
        The subset of ``columns`` whose |correlation| with ``target`` is
        >= ``threshold``, ordered by descending absolute correlation.
    """
    correlations = compute_target_correlation(df, columns, target)
    kept = correlations[correlations.abs() >= threshold].index.tolist()
    dropped = [c for c in correlations.index if c not in kept]
    if dropped:
        logger.info(
            "Dropped %d feature(s) below target-correlation threshold %.3f: %s",
            len(dropped),
            threshold,
            dropped,
        )
    return kept
