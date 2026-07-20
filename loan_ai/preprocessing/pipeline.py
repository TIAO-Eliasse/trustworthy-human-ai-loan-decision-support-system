"""Assembly of the reusable sklearn preprocessing pipeline.

The pipeline built here is the single artifact shared between training and
inference: fit once on the training split, saved with joblib, and later
loaded and called with ``.transform()`` on new applicant data by the future
Model Development / Decision Assistant modules — never re-implemented.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from loan_ai.feature_engineering.encoding import build_categorical_encoder
from loan_ai.feature_engineering.features import build_numeric_scaler
from loan_ai.feature_engineering.transformers import (
    DERIVED_RATIO_COLUMNS,
    EXTENDED_RATIO_COLUMNS,
    DomainRatioFeatureAdder,
)
from loan_ai.utils.config import AppConfig
from loan_ai.utils.exceptions import PipelineError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


def build_preprocessing_pipeline(config: AppConfig) -> Pipeline:
    """Build the full (unfitted) preprocessing pipeline from configuration.

    Structure::

        Pipeline(
            [ratio_features?]: DomainRatioFeatureAdder   # optional, config-gated
            column_transformer: ColumnTransformer(
                numeric:     SimpleImputer(median) -> StandardScaler?
                categorical: SimpleImputer(most_frequent) -> OneHotEncoder
            )
        )

    Args:
        config: The validated application configuration.

    Returns:
        An unfitted scikit-learn ``Pipeline``.
    """
    numeric_columns = list(config.columns.numerical)
    if config.feature_engineering.add_domain_ratios:
        numeric_columns = [*numeric_columns, *DERIVED_RATIO_COLUMNS]
        if config.feature_engineering.add_extended_ratios:
            numeric_columns = [*numeric_columns, *EXTENDED_RATIO_COLUMNS]
    categorical_columns = list(config.columns.categorical)

    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if config.feature_engineering.scale_numeric:
        numeric_steps.append(("scaler", build_numeric_scaler()))
    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", build_categorical_encoder()),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )

    steps: list[tuple[str, Any]] = []
    if config.feature_engineering.add_domain_ratios:
        steps.append(
            (
                "ratio_features",
                DomainRatioFeatureAdder(include_extended=config.feature_engineering.add_extended_ratios),
            )
        )
    steps.append(("column_transformer", column_transformer))

    logger.info(
        "Built preprocessing pipeline: numeric=%d cols, categorical=%d cols, "
        "domain_ratios=%s, extended_ratios=%s, scale_numeric=%s",
        len(numeric_columns),
        len(categorical_columns),
        config.feature_engineering.add_domain_ratios,
        config.feature_engineering.add_extended_ratios,
        config.feature_engineering.scale_numeric,
    )
    return Pipeline(steps)


def get_output_feature_names(pipeline: Pipeline) -> list[str]:
    """Extract output column names from a fitted preprocessing pipeline.

    Args:
        pipeline: A fitted pipeline built by ``build_preprocessing_pipeline``.

    Returns:
        List of output feature names, in the order produced by ``.transform()``.

    Raises:
        PipelineError: If the pipeline has not been fitted yet.
    """
    try:
        column_transformer: ColumnTransformer = pipeline.named_steps["column_transformer"]
        return list(column_transformer.get_feature_names_out())
    except Exception as exc:  # not fitted, or unexpected structure
        raise PipelineError(f"Could not extract feature names from pipeline: {exc}") from exc


def fit_transform_splits(
    pipeline: Pipeline,
    train_X: pd.DataFrame,
    val_X: pd.DataFrame,
    test_X: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit the pipeline on the training split only, then transform all splits.

    Fitting exclusively on ``train_X`` (imputer medians/modes, scaler
    mean/std, one-hot categories) and only calling ``.transform()`` on
    ``val_X``/``test_X`` is what prevents information leakage from
    validation/test data into the training-derived statistics.

    Args:
        pipeline: An unfitted pipeline from ``build_preprocessing_pipeline``.
        train_X: Training feature DataFrame.
        val_X: Validation feature DataFrame.
        test_X: Test feature DataFrame.

    Returns:
        A tuple of transformed ``(train, val, test)`` DataFrames with named
        columns from ``get_output_feature_names``.
    """
    train_arr = pipeline.fit_transform(train_X)
    feature_names = get_output_feature_names(pipeline)

    val_arr = pipeline.transform(val_X)
    test_arr = pipeline.transform(test_X)

    def _to_df(arr: np.ndarray, index: pd.Index) -> pd.DataFrame:
        return pd.DataFrame(arr, columns=feature_names, index=index)

    logger.info(
        "Fitted pipeline on %d training rows; transformed val=%d, test=%d rows into %d features",
        len(train_X),
        len(val_X),
        len(test_X),
        len(feature_names),
    )
    return (
        _to_df(train_arr, train_X.index),
        _to_df(val_arr, val_X.index),
        _to_df(test_arr, test_X.index),
    )
