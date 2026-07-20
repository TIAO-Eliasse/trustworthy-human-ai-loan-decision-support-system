"""Orchestrates the full Module 2 training strategy.

Sequence: baseline -> Phase 1 randomized search -> Phase 2 grid search
(refit on full training data) -> repeated CV robustness check -> point
evaluation on validation and test. Each step is a thin call into
``random_forest.py``, ``optimization.py``, or ``evaluation/metrics.py`` —
this module only sequences them and carries results between steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from loan_ai.evaluation.metrics import compute_classification_metrics, repeated_stratified_cv
from loan_ai.models.optimization import (
    build_grid_around_best,
    run_grid_search,
    run_randomized_search,
)
from loan_ai.models.random_forest import build_baseline_random_forest
from loan_ai.utils.config import ModelTrainingConfig
from loan_ai.utils.exceptions import ModelTrainingError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class DataSplits:
    """Feature/target arrays for train, validation, and test, plus feature names."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    feature_names: list[str]


@dataclass
class TrainingArtifacts:
    """Every artifact produced by the Module 2 training strategy."""

    baseline_model: RandomForestClassifier
    baseline_val_metrics: dict[str, float]
    baseline_test_metrics: dict[str, float]
    randomized_search: RandomizedSearchCV
    grid_search: GridSearchCV
    best_model: RandomForestClassifier
    cv_summary: dict[str, dict[str, Any]]
    best_model_val_metrics: dict[str, float]
    best_model_test_metrics: dict[str, float]
    feature_names: list[str]


def load_processed_splits(config: ModelTrainingConfig) -> DataSplits:
    """Load the Module 1 processed train/val/test CSVs and split features from target.

    Args:
        config: The validated model training configuration.

    Returns:
        A ``DataSplits`` bundle.

    Raises:
        ModelTrainingError: If a processed CSV is missing or unreadable.
    """
    processed_dir = config.resolve(config.data.processed_dir)
    target_column = config.data.target_column

    def _load(filename: str) -> pd.DataFrame:
        path = processed_dir / filename
        if not path.is_file():
            raise ModelTrainingError(
                f"Processed data file not found: {path}. Run Module 1 "
                f"(scripts/run_data_engineering.py) first."
            )
        return pd.read_csv(path)

    train_df = _load(config.data.train_file)
    val_df = _load(config.data.val_file)
    test_df = _load(config.data.test_file)

    feature_names = [c for c in train_df.columns if c != target_column]

    splits = DataSplits(
        X_train=train_df[feature_names],
        y_train=train_df[target_column],
        X_val=val_df[feature_names],
        y_val=val_df[target_column],
        X_test=test_df[feature_names],
        y_test=test_df[target_column],
        feature_names=feature_names,
    )
    logger.info(
        "Loaded processed splits: train=%d, val=%d, test=%d, features=%d",
        len(splits.X_train),
        len(splits.X_val),
        len(splits.X_test),
        len(feature_names),
    )
    return splits


def evaluate_on_split(
    model: RandomForestClassifier, X: pd.DataFrame, y: pd.Series
) -> dict[str, float]:
    """Compute the full metric suite for a fitted model on one data split.

    Args:
        model: A fitted classifier exposing ``predict`` and ``predict_proba``.
        X: Feature matrix.
        y: True target values.

    Returns:
        The metric dict from ``compute_classification_metrics``.
    """
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)
    return compute_classification_metrics(y, y_pred, y_proba)


def train_and_optimize(config: ModelTrainingConfig, data: DataSplits) -> TrainingArtifacts:
    """Run the full Module 2 training strategy end to end.

    Steps: baseline model -> evaluate on validation -> Phase 1 randomized
    search -> Phase 2 grid search around the winner -> repeated stratified
    CV on the final model -> point evaluation on validation and test.

    Args:
        config: The validated model training configuration.
        data: Processed train/val/test splits from ``load_processed_splits``.

    Returns:
        A ``TrainingArtifacts`` bundle with every model, search object, and
        metric produced along the way.
    """
    seed = config.seed

    logger.info("Step 1/4: building and evaluating the baseline Random Forest...")
    baseline_model = build_baseline_random_forest(config.model, seed)
    baseline_model.fit(data.X_train, data.y_train)
    baseline_val_metrics = evaluate_on_split(baseline_model, data.X_val, data.y_val)
    baseline_test_metrics = evaluate_on_split(baseline_model, data.X_test, data.y_test)
    logger.info("Baseline validation metrics: %s", baseline_val_metrics)
    logger.info("Baseline test metrics: %s", baseline_test_metrics)

    logger.info("Step 2/4: Phase 1 RandomizedSearchCV...")
    randomized_search = run_randomized_search(
        data.X_train, data.y_train, seed, config.search.randomized, config.search.scoring
    )

    logger.info("Step 2/4: Phase 2 GridSearchCV (focused around Phase 1 winner)...")
    param_grid = build_grid_around_best(randomized_search.best_params_, config.search.grid)
    grid_search = run_grid_search(
        data.X_train, data.y_train, seed, param_grid, config.search.grid, config.search.scoring
    )
    best_model = grid_search.best_estimator_

    logger.info("Step 3/4: Repeated Stratified K-Fold CV on the best model...")
    cv_summary = repeated_stratified_cv(
        best_model, data.X_train, data.y_train, config.cv.n_splits, config.cv.n_repeats, seed
    )

    logger.info("Step 4/4: final evaluation on validation and test sets...")
    best_model_val_metrics = evaluate_on_split(best_model, data.X_val, data.y_val)
    best_model_test_metrics = evaluate_on_split(best_model, data.X_test, data.y_test)
    logger.info("Best model validation metrics: %s", best_model_val_metrics)
    logger.info("Best model test metrics: %s", best_model_test_metrics)

    return TrainingArtifacts(
        baseline_model=baseline_model,
        baseline_val_metrics=baseline_val_metrics,
        baseline_test_metrics=baseline_test_metrics,
        randomized_search=randomized_search,
        grid_search=grid_search,
        best_model=best_model,
        cv_summary=cv_summary,
        best_model_val_metrics=best_model_val_metrics,
        best_model_test_metrics=best_model_test_metrics,
        feature_names=data.feature_names,
    )
