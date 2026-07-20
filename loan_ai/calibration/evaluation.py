"""Model comparison, selection, and full Module 3 orchestration.

Fits calibrators on the validation split (never touched by the base
model's training in Module 2), evaluates every model (original + each
calibrator) on the held-out test split exactly once, selects the best
model by calibration quality — never by accuracy/AUC, see
:func:`select_best_calibrated_model` — generates all figures, and
persists everything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd

from loan_ai.calibration.calibrator import fit_all_calibrators
from loan_ai.calibration.metrics import compute_calibration_metrics
from loan_ai.calibration.plots import generate_all_calibration_figures
from loan_ai.calibration.utils import analyze_probability_distribution, load_base_model
from loan_ai.utils.config import CalibrationConfig
from loan_ai.utils.exceptions import CalibrationError
from loan_ai.utils.io import save_json
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)

ORIGINAL_MODEL_NAME = "Original (uncalibrated)"
METHOD_DISPLAY_NAMES: dict[str, str] = {
    "sigmoid": "Platt Scaling (Sigmoid)",
    "isotonic": "Isotonic Regression",
}


@dataclass
class CalibrationData:
    """Validation (for fitting calibrators) and test (for final evaluation) splits."""

    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    feature_names: list[str]


@dataclass
class CalibrationArtifacts:
    """Everything produced by the Module 3 calibration pipeline."""

    base_model: Any
    calibrators: dict[str, Any]
    val_probability_analysis: dict[str, float]
    results: dict[str, dict[str, Any]]
    predictions: dict[str, dict[str, np.ndarray]]
    best_model_name: str
    best_model: Any
    selection_justification: str


def load_calibration_data(config: CalibrationConfig) -> CalibrationData:
    """Load the Module 1 processed validation and test splits.

    Args:
        config: The validated calibration configuration.

    Returns:
        A ``CalibrationData`` bundle.

    Raises:
        CalibrationError: If a processed CSV is missing.
    """
    processed_dir = config.resolve(config.data.processed_dir)
    target_column = config.data.target_column

    def _load(filename: str) -> pd.DataFrame:
        path = processed_dir / filename
        if not path.is_file():
            raise CalibrationError(
                f"Processed data file not found: {path}. Run Module 1 "
                f"(scripts/run_data_engineering.py) first."
            )
        return pd.read_csv(path)

    val_df = _load(config.data.val_file)
    test_df = _load(config.data.test_file)
    feature_names = [c for c in val_df.columns if c != target_column]

    data = CalibrationData(
        X_val=val_df[feature_names],
        y_val=val_df[target_column],
        X_test=test_df[feature_names],
        y_test=test_df[target_column],
        feature_names=feature_names,
    )
    logger.info(
        "Loaded calibration data: val=%d, test=%d, features=%d",
        len(data.X_val),
        len(data.X_test),
        len(feature_names),
    )
    return data


def build_predictions(
    models: dict[str, Any], X: pd.DataFrame
) -> dict[str, dict[str, np.ndarray]]:
    """Run every model's predict/predict_proba once on the same feature matrix.

    Args:
        models: Dict mapping display name to a fitted classifier.
        X: Feature matrix to predict on (the held-out test set).

    Returns:
        Dict keyed by model name, each with ``y_pred`` and
        ``y_proba_positive`` arrays.
    """
    predictions: dict[str, dict[str, np.ndarray]] = {}
    for name, model in models.items():
        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)
        y_proba_positive = y_proba[:, 1] if np.ndim(y_proba) == 2 else y_proba
        predictions[name] = {"y_pred": y_pred, "y_proba_positive": y_proba_positive}
    return predictions


def evaluate_models(
    y_true: np.ndarray, predictions: dict[str, dict[str, np.ndarray]], n_bins: int
) -> dict[str, dict[str, Any]]:
    """Compute the full calibration metric suite for every model.

    Args:
        y_true: Ground-truth binary labels (0/1) for the test set.
        predictions: Output of :func:`build_predictions`.
        n_bins: Number of bins for ECE/MCE.

    Returns:
        Dict keyed by model name, each value the metric dict from
        ``compute_calibration_metrics``.
    """
    return {
        name: compute_calibration_metrics(
            y_true, preds["y_pred"], preds["y_proba_positive"], n_bins
        )
        for name, preds in predictions.items()
    }


def select_best_calibrated_model(results: dict[str, dict[str, Any]]) -> tuple[str, str]:
    """Select the best model by calibration quality, not discrimination.

    Ranked primarily by Expected Calibration Error, tie-broken by Brier
    Score (a proper scoring rule sensitive to both calibration and
    discrimination). Deliberately *not* ranked by accuracy or ROC-AUC:
    those measure how well the model ranks/separates classes, which a
    monotonic calibration transform (Platt/isotonic) does not change in
    principle — judging calibration methods by a discrimination metric
    would defeat the purpose of this module.

    Args:
        results: Output of :func:`evaluate_models`.

    Returns:
        A ``(best_model_name, justification)`` tuple; the justification is
        a human-readable ranking of every model by ECE/Brier.
    """
    ranked = sorted(results.items(), key=lambda item: (item[1]["ece"], item[1]["brier_score"]))
    best_name, best_metrics = ranked[0]

    ranking_lines = [
        f"{name}: ECE={metrics['ece']:.4f}, Brier={metrics['brier_score']:.4f}"
        for name, metrics in ranked
    ]
    justification = (
        f"Selected '{best_name}' — lowest Expected Calibration Error "
        f"(ECE={best_metrics['ece']:.4f}), Brier Score={best_metrics['brier_score']:.4f}. "
        f"Full ranking (best to worst): " + " | ".join(ranking_lines)
    )
    logger.info(justification)
    return best_name, justification


def run_calibration_pipeline(config: CalibrationConfig) -> CalibrationArtifacts:
    """Execute the full Module 3 Probability Calibration pipeline.

    Steps: load base model + val/test data -> analyze raw validation
    probabilities -> fit Platt/isotonic calibrators on validation -> build
    predictions for every model on test -> compute metrics -> select the
    best-calibrated model -> generate figures -> persist everything.

    Args:
        config: The validated calibration configuration.

    Returns:
        The full ``CalibrationArtifacts`` bundle.
    """
    base_model = load_base_model(config.base_model_path)
    data = load_calibration_data(config)

    logger.info("Step 1/6: analyzing raw (uncalibrated) validation-set probabilities...")
    raw_val_proba = base_model.predict_proba(data.X_val)
    raw_val_proba_positive = raw_val_proba[:, 1] if np.ndim(raw_val_proba) == 2 else raw_val_proba
    val_probability_analysis = analyze_probability_distribution(raw_val_proba_positive)
    logger.info("Raw validation probability distribution: %s", val_probability_analysis)

    logger.info(
        "Step 2/6: fitting calibrators (%s) on the validation split...",
        config.calibration.methods,
    )
    calibrators = fit_all_calibrators(
        base_model, config.calibration.methods, data.X_val, data.y_val
    )

    logger.info("Step 3/6: generating predictions for every model on the held-out test set...")
    models_by_name: dict[str, Any] = {ORIGINAL_MODEL_NAME: base_model}
    for method, calibrator in calibrators.items():
        models_by_name[METHOD_DISPLAY_NAMES.get(method, method)] = calibrator
    predictions = build_predictions(models_by_name, data.X_test)

    logger.info("Step 4/6: computing calibration metrics for every model...")
    y_test = data.y_test.to_numpy()
    results = evaluate_models(y_test, predictions, config.calibration.n_bins)
    for name, metrics in results.items():
        logger.info(
            "%s -- ECE=%.4f, MCE=%.4f, Brier=%.4f, LogLoss=%.4f, ROC-AUC=%.4f",
            name,
            metrics["ece"],
            metrics["mce"],
            metrics["brier_score"],
            metrics["log_loss"],
            metrics["roc_auc"],
        )

    logger.info("Step 5/6: selecting the best-calibrated model...")
    best_name, justification = select_best_calibrated_model(results)
    best_model = models_by_name[best_name]

    logger.info("Step 6/6: generating calibration figures...")
    figures_dir = config.resolve(config.reports.figures_dir)
    generate_all_calibration_figures(
        y_true=y_test,
        predictions=predictions,
        original_name=ORIGINAL_MODEL_NAME,
        best_name=best_name,
        output_dir=figures_dir,
        n_bins=config.calibration.n_bins,
    )

    artifacts = CalibrationArtifacts(
        base_model=base_model,
        calibrators=calibrators,
        val_probability_analysis=val_probability_analysis,
        results=results,
        predictions=predictions,
        best_model_name=best_name,
        best_model=best_model,
        selection_justification=justification,
    )
    persist_calibration_artifacts(config, artifacts)
    logger.info("Module 3 (Probability Calibration) completed successfully.")
    return artifacts


def persist_calibration_artifacts(
    config: CalibrationConfig, artifacts: CalibrationArtifacts
) -> None:
    """Persist the best calibrated model, individual calibrators, and the report.

    Args:
        config: The validated calibration configuration.
        artifacts: The result of :func:`run_calibration_pipeline`.
    """
    model_dir = config.resolve(config.artifacts.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(artifacts.best_model, config.best_calibrated_model_path)
    logger.info(
        "Saved best calibrated model ('%s') to %s",
        artifacts.best_model_name,
        config.best_calibrated_model_path,
    )

    if "sigmoid" in artifacts.calibrators:
        joblib.dump(
            artifacts.calibrators["sigmoid"], model_dir / config.artifacts.sigmoid_model_filename
        )
    if "isotonic" in artifacts.calibrators:
        joblib.dump(
            artifacts.calibrators["isotonic"], model_dir / config.artifacts.isotonic_model_filename
        )

    report = {
        "val_probability_analysis": artifacts.val_probability_analysis,
        "results": artifacts.results,
        "best_model_name": artifacts.best_model_name,
        "selection_justification": artifacts.selection_justification,
    }
    save_json(report, config.resolve(config.reports.calibration_report_path))
