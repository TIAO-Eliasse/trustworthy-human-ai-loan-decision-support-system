from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from loan_ai.models.trainer import load_processed_splits, train_and_optimize
from loan_ai.utils.config import (
    GridSearchConfig,
    ModelArtifactsConfig,
    ModelDataConfig,
    ModelEvaluationConfig,
    ModelReportsConfig,
    ModelTrainingConfig,
    RandomForestBaselineConfig,
    RandomizedSearchConfig,
    RepeatedCVConfig,
    SearchConfig,
)
from loan_ai.utils.exceptions import ModelTrainingError


def _write_split(path: Path, n_samples: int, seed: int) -> None:
    X, y = make_classification(
        n_samples=n_samples, n_features=6, weights=[0.65, 0.35], random_state=seed
    )
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(6)])
    df["loan_status"] = y
    df.to_csv(path, index=False)


@pytest.fixture
def small_config(tmp_path: Path) -> ModelTrainingConfig:
    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True)
    _write_split(processed_dir / "train.csv", n_samples=150, seed=0)
    _write_split(processed_dir / "val.csv", n_samples=40, seed=1)
    _write_split(processed_dir / "test.csv", n_samples=40, seed=2)

    return ModelTrainingConfig(
        seed=0,
        data=ModelDataConfig(
            processed_dir="data/processed",
            train_file="train.csv",
            val_file="val.csv",
            test_file="test.csv",
            target_column="loan_status",
        ),
        model=RandomForestBaselineConfig(n_estimators=20),
        search=SearchConfig(
            scoring="roc_auc",
            randomized=RandomizedSearchConfig(n_iter=2, cv_folds=3),
            grid=GridSearchConfig(
                cv_folds=3,
                n_estimators_span=10,
                max_depth_span=2,
                min_samples_split_span=1,
                min_samples_leaf_span=1,
            ),
        ),
        cv=RepeatedCVConfig(n_splits=3, n_repeats=1),
        evaluation=ModelEvaluationConfig(decision_threshold=0.5),
        reports=ModelReportsConfig(
            figures_dir="reports/figures/model",
            metrics_report_path="reports/model_metrics.json",
            cv_results_path="reports/model_cv_results.json",
            training_config_snapshot_path="reports/model_training_config.json",
        ),
        artifacts=ModelArtifactsConfig(
            model_dir="artifacts/models",
            best_model_filename="best_random_forest.pkl",
            baseline_model_filename="baseline_random_forest.pkl",
            randomized_search_path="artifacts/models/randomized_search.joblib",
            grid_search_path="artifacts/models/grid_search.joblib",
        ),
        project_root=tmp_path,
    )


def test_load_processed_splits(small_config: ModelTrainingConfig) -> None:
    data = load_processed_splits(small_config)

    assert len(data.X_train) == 150
    assert len(data.X_val) == 40
    assert len(data.X_test) == 40
    assert "loan_status" not in data.feature_names
    assert set(np.unique(data.y_train)) <= {0, 1}


def test_load_processed_splits_missing_file_raises(small_config: ModelTrainingConfig) -> None:
    (small_config.resolve("data/processed") / "train.csv").unlink()

    with pytest.raises(ModelTrainingError):
        load_processed_splits(small_config)


def test_train_and_optimize_end_to_end(small_config: ModelTrainingConfig) -> None:
    data = load_processed_splits(small_config)

    artifacts = train_and_optimize(small_config, data)

    assert hasattr(artifacts.best_model, "predict_proba")
    assert hasattr(artifacts.baseline_model, "predict_proba")
    assert "roc_auc" in artifacts.baseline_val_metrics
    assert "roc_auc" in artifacts.baseline_test_metrics
    assert "roc_auc" in artifacts.best_model_val_metrics
    assert "roc_auc" in artifacts.best_model_test_metrics
    assert "roc_auc" in artifacts.cv_summary
    assert artifacts.cv_summary["roc_auc"]["n_folds"] == 3  # 3 splits x 1 repeat
    assert artifacts.feature_names == data.feature_names
