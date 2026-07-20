from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import make_classification

from loan_ai.models.trainer import load_processed_splits, train_and_optimize
from loan_ai.training.train import persist_artifacts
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
from loan_ai.utils.io import load_json


def _write_split(path: Path, n_samples: int, seed: int) -> None:
    X, y = make_classification(
        n_samples=n_samples, n_features=6, weights=[0.65, 0.35], random_state=seed
    )
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(6)])
    df["loan_status"] = y
    df.to_csv(path, index=False)


def _make_config(tmp_path: Path) -> ModelTrainingConfig:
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


def test_persist_artifacts_saves_both_models_and_metrics(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    data = load_processed_splits(config)
    artifacts = train_and_optimize(config, data)

    persist_artifacts(config, artifacts)

    assert config.best_model_path.is_file()
    assert config.baseline_model_path.is_file()
    assert config.best_model_path != config.baseline_model_path

    best_loaded = joblib.load(config.best_model_path)
    baseline_loaded = joblib.load(config.baseline_model_path)
    assert hasattr(best_loaded, "predict_proba")
    assert hasattr(baseline_loaded, "predict_proba")

    metrics = load_json(config.resolve(config.reports.metrics_report_path))
    assert "baseline_val_metrics" in metrics
    assert "baseline_test_metrics" in metrics
    assert "best_model_val_metrics" in metrics
    assert "best_model_test_metrics" in metrics

    assert config.resolve(config.reports.cv_results_path).is_file()
    assert config.resolve(config.reports.training_config_snapshot_path).is_file()
