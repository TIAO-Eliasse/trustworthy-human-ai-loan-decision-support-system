"""Module 4 orchestration: load -> verify calibration -> compute uncertainty
measures -> discover thresholds -> selective prediction -> figures -> persist
(CSVs, JSON, and a human-readable Markdown report).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from loan_ai.calibration.metrics import compute_calibration_metrics
from loan_ai.calibration.utils import load_base_model
from loan_ai.evaluation.metrics import compute_classification_metrics
from loan_ai.uncertainty.confidence import compute_confidence, compute_margin_confidence
from loan_ai.uncertainty.entropy import compute_predictive_entropy, max_entropy
from loan_ai.uncertainty.plots import bin_by_value, generate_all_uncertainty_figures
from loan_ai.uncertainty.risk_analysis import compute_aurc, compute_risk_coverage_curve
from loan_ai.uncertainty.selective_prediction import compute_selective_prediction_table
from loan_ai.uncertainty.thresholds import (
    CONFIDENCE_TIER_LABELS,
    assign_confidence_tier,
    compute_confidence_tier_edges,
    discover_decision_thresholds,
    find_optimal_threshold,
    find_uncertain_probability_band,
    route_decision,
)
from loan_ai.uncertainty.variance import (
    MAX_UNIT_VARIANCE,
    compute_ensemble_measures,
    extract_random_forest,
)
from loan_ai.utils.config import UncertaintyConfig
from loan_ai.utils.exceptions import CalibrationError
from loan_ai.utils.io import save_json
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class UncertaintyData:
    """Validation (for threshold discovery) and test (for final reporting) splits."""

    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    feature_names: list[str]


@dataclass
class UncertaintyProfile:
    """Per-sample uncertainty measures for one dataset split."""

    y_true: np.ndarray
    y_pred: np.ndarray
    y_proba_positive: np.ndarray
    correct: np.ndarray
    confidence: np.ndarray
    margin_confidence: np.ndarray
    entropy: np.ndarray
    voting_variance: np.ndarray
    voting_disagreement: np.ndarray
    prediction_variance: np.ndarray
    uncertainty_score: np.ndarray


@dataclass
class UncertaintyArtifacts:
    """Everything produced by the Module 4 uncertainty estimation pipeline."""

    calibration_check: dict[str, Any]
    val_profile: UncertaintyProfile
    test_profile: UncertaintyProfile
    tier_edges: np.ndarray
    thresholds: dict[str, Any]
    risk_coverage_df: pd.DataFrame
    selective_table: pd.DataFrame
    aurc: float
    confidence_scores_df: pd.DataFrame
    uncertainty_scores_df: pd.DataFrame
    optimal_threshold_info: dict[str, Any]
    optimal_threshold_test_metrics: dict[str, float]
    uncertain_probability_band: dict[str, Any]


def load_uncertainty_data(config: UncertaintyConfig) -> UncertaintyData:
    """Load the Module 1 processed validation and test splits.

    Args:
        config: The validated uncertainty configuration.

    Returns:
        An ``UncertaintyData`` bundle.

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

    data = UncertaintyData(
        X_val=val_df[feature_names],
        y_val=val_df[target_column],
        X_test=test_df[feature_names],
        y_test=test_df[target_column],
        feature_names=feature_names,
    )
    logger.info(
        "Loaded uncertainty data: val=%d, test=%d, features=%d",
        len(data.X_val),
        len(data.X_test),
        len(feature_names),
    )
    return data


def compute_composite_uncertainty(
    entropy: np.ndarray, prediction_variance: np.ndarray, entropy_base: float | None
) -> np.ndarray:
    """Combine entropy and tree-prediction variance into one [0, 1] uncertainty index.

    Both components are min-max normalized against their theoretical maxima
    (``ln(2)`` for binary entropy, ``0.25`` for a [0,1]-bounded variance)
    before averaging, so neither component dominates purely due to scale.

    Args:
        entropy: Predictive entropy per sample.
        prediction_variance: Per-sample variance of tree P(y=1) outputs.
        entropy_base: The log base ``entropy`` was computed in (must match
            what was passed to ``compute_predictive_entropy``).

    Returns:
        Composite uncertainty score per sample, in [0, 1].
    """
    normalized_entropy = entropy / max_entropy(entropy_base)
    normalized_variance = np.clip(prediction_variance / MAX_UNIT_VARIANCE, 0, 1)
    return (normalized_entropy + normalized_variance) / 2


def compute_uncertainty_profile(
    model: Any, rf: Any, X: pd.DataFrame, y: pd.Series, entropy_base: float | None
) -> UncertaintyProfile:
    """Compute every uncertainty measure for one dataset split.

    Args:
        model: The calibrated model (used for predictions).
        rf: The unwrapped Random Forest (used for per-tree measures).
        X: Feature matrix.
        y: True labels.
        entropy_base: Log base for entropy (``None`` = natural log).

    Returns:
        An ``UncertaintyProfile`` with every measure computed.
    """
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)
    y_proba_positive = y_proba[:, 1] if np.ndim(y_proba) == 2 else y_proba
    y_true = np.asarray(y)
    correct = (y_pred == y_true).astype(int)

    confidence = compute_confidence(y_proba_positive)
    margin_confidence = compute_margin_confidence(y_proba_positive)
    entropy = compute_predictive_entropy(y_proba_positive, base=entropy_base)
    ensemble = compute_ensemble_measures(rf, X)
    uncertainty_score = compute_composite_uncertainty(
        entropy, ensemble["prediction_variance"], entropy_base
    )

    return UncertaintyProfile(
        y_true=y_true,
        y_pred=y_pred,
        y_proba_positive=y_proba_positive,
        correct=correct,
        confidence=confidence,
        margin_confidence=margin_confidence,
        entropy=entropy,
        voting_variance=ensemble["voting_variance"],
        voting_disagreement=ensemble["voting_disagreement"],
        prediction_variance=ensemble["prediction_variance"],
        uncertainty_score=uncertainty_score,
    )


def run_uncertainty_pipeline(config: UncertaintyConfig) -> UncertaintyArtifacts:
    """Execute the full Module 4 Uncertainty Estimation pipeline.

    Steps: load calibrated model + val/test data -> verify calibration on
    test -> compute all uncertainty measures on val (for threshold
    discovery) and test (for final reporting) -> derive confidence tier
    edges + decision thresholds from validation -> selective prediction
    analysis on test -> generate figures -> persist CSVs/JSON/Markdown.

    Args:
        config: The validated uncertainty configuration.

    Returns:
        The full ``UncertaintyArtifacts`` bundle.
    """
    model = load_base_model(config.calibrated_model_path)
    rf = extract_random_forest(model)
    data = load_uncertainty_data(config)

    logger.info("Step 1/9: verifying calibration performance on the test set...")
    y_test = data.y_test.to_numpy()
    test_proba = model.predict_proba(data.X_test)
    test_proba_positive = test_proba[:, 1] if np.ndim(test_proba) == 2 else test_proba
    test_pred = model.predict(data.X_test)
    calibration_check = compute_calibration_metrics(
        y_test, test_pred, test_proba_positive, n_bins=10
    )
    logger.info(
        "Calibration check (test): ECE=%.4f, Brier=%.4f, ROC-AUC=%.4f",
        calibration_check["ece"],
        calibration_check["brier_score"],
        calibration_check["roc_auc"],
    )

    logger.info("Step 2/9: computing uncertainty measures on validation and test...")
    entropy_base = config.uncertainty.entropy_base
    val_profile = compute_uncertainty_profile(model, rf, data.X_val, data.y_val, entropy_base)
    test_profile = compute_uncertainty_profile(model, rf, data.X_test, data.y_test, entropy_base)

    logger.info("Step 3/9: deriving confidence tier edges from validation...")
    tier_edges = compute_confidence_tier_edges(
        val_profile.confidence, config.uncertainty.n_confidence_tiers
    )

    logger.info("Step 4/9: discovering data-driven decision-routing thresholds from validation...")
    thresholds = discover_decision_thresholds(
        val_profile.confidence,
        val_profile.correct,
        config.thresholds.auto_risk_factor,
        config.thresholds.human_risk_factor,
    )

    logger.info(
        "Step 5/9: finding the cost-minimizing classification threshold from validation..."
    )
    optimal_threshold_info = find_optimal_threshold(
        val_profile.y_true,
        val_profile.y_proba_positive,
        config.thresholds.cost_false_approval,
        config.thresholds.cost_false_rejection,
    )
    optimal_threshold = optimal_threshold_info["optimal_threshold"]
    val_pred_optimal = (val_profile.y_proba_positive >= optimal_threshold).astype(int)
    val_correct_optimal = (val_pred_optimal == val_profile.y_true).astype(int)
    test_pred_optimal = (test_profile.y_proba_positive >= optimal_threshold).astype(int)
    test_correct_optimal = (test_pred_optimal == test_profile.y_true).astype(int)
    optimal_threshold_test_metrics = compute_classification_metrics(
        test_profile.y_true, test_pred_optimal, test_profile.y_proba_positive
    )
    logger.info(
        "Test-set accuracy at optimal threshold (%.4f): %.4f (vs. %.4f at naive 0.5)",
        optimal_threshold,
        optimal_threshold_test_metrics["accuracy"],
        test_profile.correct.mean(),
    )

    logger.info(
        "Step 6/9: locating the uncertain probability band from validation (raw probability, "
        "not confidence)..."
    )
    val_probability_bin_stats = bin_by_value(
        val_profile.y_proba_positive, val_correct_optimal, config.uncertainty.n_confidence_tiers * 2
    )
    uncertain_probability_band = find_uncertain_probability_band(
        val_probability_bin_stats, min_acceptable_accuracy=1 - thresholds["overall_error_rate"]
    )

    logger.info("Step 7/9: selective prediction analysis on the test set...")
    n_thresholds = config.uncertainty.n_risk_coverage_thresholds
    risk_coverage_df = compute_risk_coverage_curve(
        test_profile.confidence, test_profile.correct, n_thresholds
    )
    selective_table = compute_selective_prediction_table(
        test_profile.confidence, test_profile.correct, n_thresholds
    )
    aurc = compute_aurc(risk_coverage_df)
    logger.info("Area Under the Risk-Coverage Curve (test): %.4f", aurc)

    logger.info("Step 8/9: generating uncertainty figures...")
    figures_dir = config.resolve(config.reports.figures_dir)
    generate_all_uncertainty_figures(
        y_true=y_test,
        y_proba_positive=test_profile.y_proba_positive,
        confidence=test_profile.confidence,
        entropy=test_profile.entropy,
        prediction_variance=test_profile.prediction_variance,
        uncertainty_score=test_profile.uncertainty_score,
        correct=test_profile.correct,
        risk_coverage_df=risk_coverage_df,
        selective_table=selective_table,
        output_dir=figures_dir,
        correct_at_optimal_threshold=test_correct_optimal,
    )

    logger.info("Step 9/9: assembling output tables and persisting...")
    test_tier = assign_confidence_tier(test_profile.confidence, tier_edges)
    test_route = route_decision(
        test_profile.confidence, thresholds["auto_threshold"], thresholds["human_threshold"]
    )

    confidence_scores_df = pd.DataFrame(
        {
            "confidence": test_profile.confidence,
            "margin_confidence": test_profile.margin_confidence,
            "confidence_tier": test_tier,
        }
    )
    uncertainty_scores_df = pd.DataFrame(
        {
            "predicted_class": test_profile.y_pred,
            "predicted_class_optimal_threshold": test_pred_optimal,
            "predicted_proba_positive": test_profile.y_proba_positive,
            "true_label": test_profile.y_true,
            "correct": test_profile.correct,
            "correct_optimal_threshold": test_correct_optimal,
            "confidence": test_profile.confidence,
            "margin_confidence": test_profile.margin_confidence,
            "entropy": test_profile.entropy,
            "voting_variance": test_profile.voting_variance,
            "voting_disagreement": test_profile.voting_disagreement,
            "prediction_variance": test_profile.prediction_variance,
            "uncertainty_score": test_profile.uncertainty_score,
            "confidence_tier": test_tier,
            "decision_route": test_route,
        }
    )

    artifacts = UncertaintyArtifacts(
        calibration_check=calibration_check,
        val_profile=val_profile,
        test_profile=test_profile,
        tier_edges=tier_edges,
        thresholds=thresholds,
        risk_coverage_df=risk_coverage_df,
        selective_table=selective_table,
        aurc=aurc,
        optimal_threshold_info=optimal_threshold_info,
        optimal_threshold_test_metrics=optimal_threshold_test_metrics,
        uncertain_probability_band=uncertain_probability_band,
        confidence_scores_df=confidence_scores_df,
        uncertainty_scores_df=uncertainty_scores_df,
    )
    persist_uncertainty_artifacts(config, artifacts)
    logger.info("Module 4 (Uncertainty Estimation) completed successfully.")
    return artifacts


def generate_markdown_report(artifacts: UncertaintyArtifacts) -> str:
    """Render the human-readable Module 4 summary report.

    Args:
        artifacts: The result of :func:`run_uncertainty_pipeline`.

    Returns:
        The full Markdown report as a string.
    """
    tier_counts = artifacts.uncertainty_scores_df["confidence_tier"].value_counts()
    route_counts = artifacts.uncertainty_scores_df["decision_route"].value_counts()
    n_test = len(artifacts.test_profile.confidence)

    lines = [
        "# Module 4 -- Uncertainty Estimation Report",
        "",
        "## Scientific questions answered",
        "",
        f"1. **How confident is the model?** Mean confidence on the test set is "
        f"{artifacts.test_profile.confidence.mean():.4f} "
        f"(mean predictive entropy {artifacts.test_profile.entropy.mean():.4f}).",
        f"2. **Which predictions are reliable?** "
        f"{route_counts.get('Automatic AI Decision', 0)} of {n_test} test predictions "
        f"qualify for Automatic AI Decision.",
        f"3. **Which predictions are uncertain?** "
        f"{route_counts.get('Senior Expert Review', 0)} test predictions fall below "
        f"the Human Review threshold and are escalated to Senior Expert Review.",
        f"4. **Which should be referred to a human expert?** "
        f"{route_counts.get('Human Review', 0)} test predictions route to Human Review.",
        "",
        "## Calibration check (prerequisite for this module)",
        "",
        f"- Expected Calibration Error (ECE): {artifacts.calibration_check['ece']:.4f}",
        f"- Brier Score: {artifacts.calibration_check['brier_score']:.4f}",
        f"- ROC-AUC: {artifacts.calibration_check['roc_auc']:.4f}",
        "",
        "## Confidence tier distribution (test set)",
        "",
    ]
    for tier in CONFIDENCE_TIER_LABELS:
        lines.append(f"- {tier}: {int(tier_counts.get(tier, 0))}")
    lines += [
        "",
        "## Decision routing thresholds (data-driven, derived from validation)",
        "",
        artifacts.thresholds["justification"],
        "",
        "## Selective prediction summary (test set)",
        "",
        f"- Area Under the Risk-Coverage Curve (AURC): {artifacts.aurc:.4f} (lower is better)",
        "",
        "## Cost-minimizing classification threshold (data-driven, derived from validation)",
        "",
        f"- Naive threshold (0.5): total validation cost "
        f"{artifacts.optimal_threshold_info['naive_total_cost']:.2f}",
        f"- Optimal threshold ({artifacts.optimal_threshold_info['optimal_threshold']:.4f}): "
        f"total validation cost {artifacts.optimal_threshold_info['optimal_total_cost']:.2f} "
        f"(cost ratio: false approval="
        f"{artifacts.optimal_threshold_info['cost_false_approval']:.1f}, false rejection="
        f"{artifacts.optimal_threshold_info['cost_false_rejection']:.1f})",
        f"- Test-set accuracy at the optimal threshold: "
        f"{artifacts.optimal_threshold_test_metrics['accuracy']:.4f} "
        f"(precision={artifacts.optimal_threshold_test_metrics['precision']:.4f}, "
        f"recall={artifacts.optimal_threshold_test_metrics['recall']:.4f}, "
        f"F1={artifacts.optimal_threshold_test_metrics['f1_score']:.4f})",
        "",
        "## Uncertain probability band (raw P(Rejected), not confidence)",
        "",
        (
            f"- Below acceptable accuracy "
            f"({artifacts.uncertain_probability_band['min_acceptable_accuracy']:.4f}) for "
            f"P(Rejected) in [{artifacts.uncertain_probability_band['lower']:.4f}, "
            f"{artifacts.uncertain_probability_band['upper']:.4f}] -- this range, not a "
            f"symmetric confidence cutoff, is where a human should decide."
            if artifacts.uncertain_probability_band["lower"] is not None
            else "- Every probability bin meets the acceptable accuracy floor -- no band flagged."
        ),
        "",
        "## Figures",
        "",
        "See `reports/figures/uncertainty/` for all 12 figures "
        "(interactive `.html` + static `.png`).",
        "",
    ]
    return "\n".join(lines)


def persist_uncertainty_artifacts(
    config: UncertaintyConfig, artifacts: UncertaintyArtifacts
) -> None:
    """Persist all Module 4 outputs: CSVs, JSON thresholds, and the Markdown report.

    Args:
        config: The validated uncertainty configuration.
        artifacts: The result of :func:`run_uncertainty_pipeline`.
    """
    confidence_scores_path = config.resolve(config.reports.confidence_scores_path)
    confidence_scores_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts.confidence_scores_df.to_csv(confidence_scores_path, index=False)
    logger.info("Saved confidence scores to %s", confidence_scores_path)

    uncertainty_scores_path = config.resolve(config.reports.uncertainty_scores_path)
    artifacts.uncertainty_scores_df.to_csv(uncertainty_scores_path, index=False)
    logger.info("Saved uncertainty scores to %s", uncertainty_scores_path)

    risk_coverage_path = config.resolve(config.reports.risk_coverage_results_path)
    artifacts.selective_table.to_csv(risk_coverage_path, index=False)
    logger.info("Saved risk-coverage results to %s", risk_coverage_path)

    threshold_report = {
        **artifacts.thresholds,
        "confidence_tier_edges": artifacts.tier_edges.tolist(),
        "confidence_tier_labels": CONFIDENCE_TIER_LABELS,
        "aurc_test": artifacts.aurc,
        "calibration_check_test": artifacts.calibration_check,
        "optimal_threshold_info": artifacts.optimal_threshold_info,
        "optimal_threshold_test_metrics": artifacts.optimal_threshold_test_metrics,
        "uncertain_probability_band": artifacts.uncertain_probability_band,
    }
    save_json(threshold_report, config.resolve(config.reports.thresholds_path))

    report_path = config.resolve(config.reports.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(generate_markdown_report(artifacts), encoding="utf-8")
    logger.info("Saved uncertainty report to %s", report_path)
