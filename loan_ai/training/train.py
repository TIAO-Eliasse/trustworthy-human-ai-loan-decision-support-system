"""Module 2 training orchestration: config -> data -> train -> evaluate -> persist.

This module is imported by ``scripts/run_model_training.py``. Kept separate
from that thin CLI wrapper so the training logic is directly importable
and testable (e.g. from the future Human-AI Decision Assistant module,
or from a notebook) without going through argument parsing.
"""

from __future__ import annotations

from pathlib import Path

import joblib

from loan_ai.evaluation.plots import generate_all_evaluation_figures
from loan_ai.models.trainer import TrainingArtifacts, load_processed_splits, train_and_optimize
from loan_ai.utils.config import ModelTrainingConfig, load_model_training_config
from loan_ai.utils.io import save_json
from loan_ai.utils.logging import get_logger
from loan_ai.utils.seed import set_global_seed

logger = get_logger(__name__)


def persist_artifacts(config: ModelTrainingConfig, artifacts: TrainingArtifacts) -> None:
    """Persist the best model, search objects, metrics, and config snapshot.

    Args:
        config: The validated model training configuration.
        artifacts: The result of ``train_and_optimize``.
    """
    model_dir = config.resolve(config.artifacts.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(artifacts.best_model, config.best_model_path)
    logger.info("Saved tuned best model to %s", config.best_model_path)

    joblib.dump(artifacts.baseline_model, config.baseline_model_path)
    logger.info(
        "Saved untuned baseline model to %s (kept separately: it has genuine, non-zero "
        "errors, unlike the tuned model on this near-deterministic dataset)",
        config.baseline_model_path,
    )

    joblib.dump(
        artifacts.randomized_search, config.resolve(config.artifacts.randomized_search_path)
    )
    joblib.dump(artifacts.grid_search, config.resolve(config.artifacts.grid_search_path))

    metrics_report = {
        "baseline_val_metrics": artifacts.baseline_val_metrics,
        "baseline_test_metrics": artifacts.baseline_test_metrics,
        "best_model_val_metrics": artifacts.best_model_val_metrics,
        "best_model_test_metrics": artifacts.best_model_test_metrics,
        "randomized_search_best_params": artifacts.randomized_search.best_params_,
        "randomized_search_best_score": artifacts.randomized_search.best_score_,
        "grid_search_best_params": artifacts.grid_search.best_params_,
        "grid_search_best_score": artifacts.grid_search.best_score_,
    }
    save_json(metrics_report, config.resolve(config.reports.metrics_report_path))
    save_json(artifacts.cv_summary, config.resolve(config.reports.cv_results_path))

    config_snapshot = config.model_dump(mode="json", exclude={"project_root"})
    save_json(config_snapshot, config.resolve(config.reports.training_config_snapshot_path))


def run(config_path: str | Path) -> TrainingArtifacts:
    """Execute the full Module 2 Model Development pipeline.

    Steps: load config -> seed -> load Module 1's processed splits ->
    baseline -> two-phase hyperparameter search -> repeated CV -> point
    evaluation -> generate figures -> persist everything.

    Args:
        config_path: Path to the model training YAML configuration file.

    Returns:
        The full ``TrainingArtifacts`` bundle.
    """
    config = load_model_training_config(config_path)
    set_global_seed(config.seed)

    data = load_processed_splits(config)
    artifacts = train_and_optimize(config, data)

    figures_dir = config.resolve(config.reports.figures_dir)
    generate_all_evaluation_figures(
        best_model=artifacts.best_model,
        grid_search=artifacts.grid_search,
        randomized_search=artifacts.randomized_search,
        cv_summary=artifacts.cv_summary,
        X_train=data.X_train,
        y_train=data.y_train,
        X_test=data.X_test,
        y_test=data.y_test,
        feature_names=artifacts.feature_names,
        scoring=config.search.scoring,
        seed=config.seed,
        output_dir=figures_dir,
    )

    persist_artifacts(config, artifacts)
    logger.info("Module 2 (Model Development) completed successfully.")
    return artifacts
