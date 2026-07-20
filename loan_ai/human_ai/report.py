"""Module 5 orchestration: load -> route the test set -> simulate comparison
policies -> evaluate -> figures -> persist (CSVs, JSON, and a human-readable
Markdown report).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from loan_ai.calibration.utils import load_base_model
from loan_ai.human_ai.decision_policy import DECISION_STATE_LABELS
from loan_ai.human_ai.evaluation import evaluate_all_policies
from loan_ai.human_ai.plots import generate_all_human_ai_figures
from loan_ai.human_ai.router import (
    RoutedDataset,
    build_routing_results_table,
    compute_exposure_threshold,
    route,
)
from loan_ai.human_ai.simulation import POLICY_ADAPTIVE, SimulationInputs, run_all_policies
from loan_ai.uncertainty.report import compute_uncertainty_profile
from loan_ai.uncertainty.variance import extract_random_forest
from loan_ai.utils.config import HumanAIConfig
from loan_ai.utils.exceptions import CalibrationError
from loan_ai.utils.io import save_json
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class HumanAIData:
    """Validation (for exposure threshold + baseline thresholds) and test
    (for final routing/reporting) splits."""

    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


@dataclass
class HumanAIArtifacts:
    """Everything produced by the Module 5 Human-AI Collaboration pipeline."""

    routed: RoutedDataset
    routing_results_df: pd.DataFrame
    evaluation_df: pd.DataFrame
    policy_decisions: dict[str, Any]


def load_human_ai_data(config: HumanAIConfig) -> HumanAIData:
    """Load the Module 1 processed validation and test splits.

    Args:
        config: The validated Human-AI Collaboration configuration.

    Returns:
        A ``HumanAIData`` bundle.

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

    data = HumanAIData(
        X_val=val_df[feature_names],
        y_val=val_df[target_column],
        X_test=test_df[feature_names],
        y_test=test_df[target_column],
    )
    logger.info(
        "Loaded human-AI data: val=%d, test=%d, features=%d",
        len(data.X_val),
        len(data.X_test),
        len(feature_names),
    )
    return data


def run_human_ai_pipeline(config: HumanAIConfig) -> HumanAIArtifacts:
    """Execute the full Module 5 Human-AI Collaboration pipeline.

    Steps: load calibrated model + val/test data -> derive the high-exposure
    loan-amount threshold from validation -> route the test set (expected
    cost + business rules) -> simulate the five comparison policies ->
    evaluate every policy -> generate figures -> persist CSVs/JSON/Markdown.

    Args:
        config: The validated Human-AI Collaboration configuration.

    Returns:
        The full ``HumanAIArtifacts`` bundle.
    """
    model = load_base_model(config.calibrated_model_path)
    rf = extract_random_forest(model)
    data = load_human_ai_data(config)
    entropy_base = config.uncertainty.entropy_base

    logger.info("Step 1/6: deriving the high-exposure loan-amount threshold from validation...")
    exposure_threshold = compute_exposure_threshold(
        data.X_val, config.business_rules.high_exposure_quantile
    )
    logger.info(
        "High-exposure threshold (top %.0f%% of validation loan amounts): %.4f",
        (1 - config.business_rules.high_exposure_quantile) * 100,
        exposure_threshold,
    )

    logger.info("Step 2/6: routing the test set (expected cost + business rules)...")
    routed = route(
        model=model,
        rf=rf,
        X=data.X_test,
        y=data.y_test,
        entropy_base=entropy_base,
        exposure_threshold=exposure_threshold,
        cost_config=config.cost_model,
        business_config=config.business_rules,
    )

    logger.info("Step 3/6: computing validation uncertainty profile for baseline policies...")
    val_profile = compute_uncertainty_profile(model, rf, data.X_val, data.y_val, entropy_base)

    logger.info("Step 4/6: simulating comparison policies...")
    simulation_inputs = SimulationInputs(
        confidence=routed.profile.confidence,
        y_pred=routed.profile.y_pred,
        p_reject=routed.profile.y_proba_positive,
        val_confidence=val_profile.confidence,
        val_correct=val_profile.correct,
        adaptive_decision=routed.decision,
    )
    policy_decisions = run_all_policies(simulation_inputs, config.cost_model, config.simulation)

    logger.info("Step 5/6: evaluating every policy...")
    evaluation_df = evaluate_all_policies(
        policy_decisions=policy_decisions,
        y_true=routed.profile.y_true,
        y_pred=routed.profile.y_pred,
        confidence=routed.profile.confidence,
        uncertainty_score=routed.profile.uncertainty_score,
        cost_config=config.cost_model,
        assumed_human_accuracy=config.simulation.assumed_human_accuracy,
    )
    logger.info("\n%s", evaluation_df.to_string(index=False))

    logger.info("Step 6/6: generating figures and persisting outputs...")
    figures_dir = config.resolve(config.reports.figures_dir)
    generate_all_human_ai_figures(
        y_pred=routed.profile.y_pred,
        decision_state=routed.decision.decision_state,
        confidence=routed.profile.confidence,
        correct=routed.profile.correct,
        p_reject=routed.profile.y_proba_positive,
        y_true=routed.profile.y_true,
        cost_config=config.cost_model,
        evaluation_df=evaluation_df,
        policy_decisions=policy_decisions,
        output_dir=figures_dir,
    )

    routing_results_df = build_routing_results_table(data.X_test, routed)

    artifacts = HumanAIArtifacts(
        routed=routed,
        routing_results_df=routing_results_df,
        evaluation_df=evaluation_df,
        policy_decisions=policy_decisions,
    )
    persist_human_ai_artifacts(config, artifacts)
    logger.info("Module 5 (Human-AI Collaboration) completed successfully.")
    return artifacts


def generate_markdown_report(config: HumanAIConfig, artifacts: HumanAIArtifacts) -> str:
    """Render the human-readable Module 5 summary report.

    Args:
        config: The validated Human-AI Collaboration configuration.
        artifacts: The result of :func:`run_human_ai_pipeline`.

    Returns:
        The full Markdown report as a string.
    """
    adaptive_row = artifacts.evaluation_df.loc[
        artifacts.evaluation_df["policy"] == POLICY_ADAPTIVE
    ].iloc[0]
    decision_counts = pd.Series(artifacts.routed.decision.decision_state).value_counts()

    lines = [
        "# Module 5 -- Human-AI Collaboration Report",
        "",
        "## Scientific questions answered",
        "",
        f"1. **How much can be safely automated?** The Adaptive Routing policy "
        f"automates {adaptive_row['automation_rate']:.1%} of test-set decisions "
        f"(coverage), at {adaptive_row['selective_accuracy']:.1%} selective accuracy "
        f"on those automatic decisions.",
        f"2. **How much human workload does this save?** "
        f"{adaptive_row['human_intervention_rate']:.1%} of cases are routed to a human "
        f"(Human + Senior Review), a "
        f"{1 - adaptive_row['human_intervention_rate']:.1%} reduction in workload "
        f"versus routing everything to a human.",
        "3. **Does adding a cost model and business rules beat a naive threshold?** "
        "See `automation_statistics.csv` -- Adaptive Routing's total realized cost is "
        "compared directly against Confidence Threshold, Risk-Based, and pure "
        "Cost-Based routing on the identical test set.",
        f"4. **What does it cost, in total?** Total realized cost under Adaptive "
        f"Routing: {adaptive_row['total_expected_cost']:.2f} "
        f"(saves {adaptive_row['human_savings_vs_always_human']:.2f} vs. Always Human).",
        "",
        "## Decision distribution (test set, Adaptive Routing)",
        "",
    ]
    for state in DECISION_STATE_LABELS:
        lines.append(f"- {state}: {int(decision_counts.get(state, 0))}")
    lines += [
        "",
        "## Policy comparison (Step 4/5)",
        "",
        "```",
        artifacts.evaluation_df.drop(columns=["decision_distribution"]).to_string(index=False),
        "```",
        "",
        "## Important caveat",
        "",
        "`illustrative_overall_accuracy` for policies that route samples to a human "
        f"assumes a human accuracy of {config.simulation.assumed_human_accuracy:.1%} "
        "-- this dataset has no recorded human-review outcomes, so that figure is a "
        "documented modeling assumption, not a measurement. `selective_accuracy` (the "
        "accuracy of the AI's own automatic decisions) is real, measured against the "
        "test set's true labels.",
        "",
        "## Figures",
        "",
        "See `reports/figures/human_ai/` for all 9 figures "
        "(interactive `.html` + static `.png`).",
        "",
    ]
    return "\n".join(lines)


def persist_human_ai_artifacts(config: HumanAIConfig, artifacts: HumanAIArtifacts) -> None:
    """Persist all Module 5 outputs: CSVs, JSON summary, and the Markdown report.

    Args:
        config: The validated Human-AI Collaboration configuration.
        artifacts: The result of :func:`run_human_ai_pipeline`.
    """
    routing_results_path = config.resolve(config.reports.routing_results_path)
    routing_results_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts.routing_results_df.to_csv(routing_results_path, index=False)
    logger.info("Saved routing results to %s", routing_results_path)

    automation_statistics_path = config.resolve(config.reports.automation_statistics_path)
    artifacts.evaluation_df.to_csv(automation_statistics_path, index=False)
    logger.info("Saved automation statistics to %s", automation_statistics_path)

    adaptive_row = artifacts.evaluation_df.loc[
        artifacts.evaluation_df["policy"] == POLICY_ADAPTIVE
    ].iloc[0]
    decision_summary = {
        "decision_distribution": adaptive_row["decision_distribution"],
        "automation_rate": adaptive_row["automation_rate"],
        "human_intervention_rate": adaptive_row["human_intervention_rate"],
        "selective_accuracy": adaptive_row["selective_accuracy"],
        "mean_expected_cost": adaptive_row["mean_expected_cost"],
        "total_expected_cost": adaptive_row["total_expected_cost"],
        "human_savings_vs_always_human": adaptive_row["human_savings_vs_always_human"],
        "exposure_threshold": artifacts.routed.exposure_threshold,
        "calibration_check": artifacts.routed.calibration_check,
        "business_rule_trigger_rates": {
            rule_name: float(triggered.mean())
            for rule_name, triggered in artifacts.routed.decision.business_rules.triggered.items()
        },
    }
    save_json(decision_summary, config.resolve(config.reports.decision_summary_path))

    report_path = config.resolve(config.reports.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(generate_markdown_report(config, artifacts), encoding="utf-8")
    logger.info("Saved human-AI collaboration report to %s", report_path)
