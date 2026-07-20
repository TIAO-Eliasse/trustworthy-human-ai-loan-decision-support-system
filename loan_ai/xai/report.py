"""Module 6 orchestration.

Pipeline: load explainer + test data -> global explanations (SHAP ranking,
PDP/ICE, dependence) -> select illustrative example applicants -> local
explanations + counterfactuals + natural language for each -> feature
interactions -> figures -> persist (PNG/HTML figures, CSV/JSON, Markdown
reports).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from loan_ai.data.loader import load_raw_data
from loan_ai.data.splitter import split_data
from loan_ai.preprocessing.preprocessor import clean_data
from loan_ai.utils.config import XAIConfig, load_config
from loan_ai.utils.exceptions import CalibrationError
from loan_ai.utils.logging import get_logger
from loan_ai.xai.counterfactual import CounterfactualResult, generate_counterfactual
from loan_ai.xai.explainer import RAW_INPUT_COLUMNS, LoanExplainer
from loan_ai.xai.global_explanations import (
    compute_pdp_ice_for_top_features,
    rank_global_feature_importance,
)
from loan_ai.xai.interactions import (
    compute_shap_interaction_values,
    interaction_summary_text,
    top_interacting_pairs,
)
from loan_ai.xai.local_explanations import LocalExplanation, explain_local
from loan_ai.xai.natural_language import generate_local_explanation_text
from loan_ai.xai.plots import (
    plot_beeswarm,
    plot_decision,
    plot_force,
    plot_global_feature_importance,
    plot_global_summary,
    plot_pdp_ice,
    plot_shap_bar,
    plot_shap_dependence,
    plot_waterfall,
)

logger = get_logger(__name__)

_N_DEPENDENCE_PLOTS = 3
_N_PDP_ICE_PLOTS = 3


@dataclass
class ExampleApplicant:
    """One illustrative test-set applicant selected for the full local report."""

    category: str
    raw_row: dict[str, Any]
    local: LocalExplanation
    counterfactual: CounterfactualResult
    text: str


@dataclass
class XAIArtifacts:
    """Everything produced by the Module 6 Explainable AI pipeline."""

    ranked_features: pd.DataFrame
    pdp_ice: dict[str, dict[str, Any]]
    top_pairs: pd.DataFrame
    interaction_text: str
    examples: list[ExampleApplicant]


def load_test_data(config: XAIConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the processed test set (for global SHAP) and reconstruct the raw test set.

    The processed CSV no longer carries raw applicant values (already
    scaled/encoded), so local/counterfactual/what-if examples need the raw
    fields reconstructed. This re-runs Module 1's load -> clean -> split
    (never re-fits anything) with the same seed and config that built
    ``processed_dir``, which is deterministic and therefore reproduces the
    exact same rows in the exact same order.

    Args:
        config: The validated Explainable AI configuration.

    Returns:
        ``(X_processed, raw_test_df)`` -- row-aligned processed features and
        raw applicant fields for the test split.

    Raises:
        CalibrationError: If the processed test file is missing, or if the
            reconstructed raw split doesn't match it in size (a config mismatch).
    """
    processed_dir = config.resolve(config.data.processed_dir)
    test_path = processed_dir / config.data.test_file
    if not test_path.is_file():
        raise CalibrationError(
            f"Processed test file not found: {test_path}. Run Module 1 "
            f"(scripts/run_data_engineering.py) first."
        )
    processed_df = pd.read_csv(test_path)
    X_processed = processed_df.drop(columns=[config.data.target_column])

    raw_config_path = config.resolve(config.data.raw_config_path)
    raw_config = load_config(raw_config_path, project_root=config.project_root)
    df_raw = load_raw_data(raw_config.resolve(raw_config.data.raw_path))
    df_clean, _ = clean_data(
        df_raw,
        target_column=raw_config.data.target_column,
        id_column=raw_config.data.id_column,
        numerical_columns=raw_config.columns.numerical,
        categorical_columns=raw_config.columns.categorical,
    )
    _, _, raw_test_df = split_data(
        df_clean,
        target_column=raw_config.data.target_column,
        train_size=raw_config.split.train_size,
        val_size=raw_config.split.val_size,
        test_size=raw_config.split.test_size,
        seed=raw_config.seed,
        stratify=raw_config.split.stratify,
    )
    raw_test_df = raw_test_df.reset_index(drop=True)[RAW_INPUT_COLUMNS]

    if len(raw_test_df) != len(X_processed):
        raise CalibrationError(
            f"Reconstructed raw test split ({len(raw_test_df)} rows) does not match "
            f"the processed test split ({len(X_processed)} rows) -- "
            f"data.raw_config_path may not match the config used to build processed_dir."
        )
    return X_processed, raw_test_df


def select_example_indices(
    explainer: LoanExplainer, raw_test_df: pd.DataFrame
) -> list[tuple[int, str]]:
    """Pick a handful of illustrative applicants covering distinct decision profiles.

    Args:
        explainer: The fitted :class:`LoanExplainer`.
        raw_test_df: Raw test-set applicant rows.

    Returns:
        List of ``(row_index, category_label)`` pairs: the most confidently
        approved applicant, the most confidently rejected, the most
        borderline (closest to the 0.5 decision boundary), and the least
        trusted (lowest trust score) -- deduplicated if the same row wins
        more than one category.
    """
    outputs = explainer.explain(raw_test_df)
    candidates = [
        (int(np.argmax(outputs.proba_approve)), "Most confidently approved"),
        (int(np.argmax(outputs.proba_reject)), "Most confidently rejected"),
        (int(np.argmin(np.abs(outputs.proba_reject - 0.5))), "Most borderline"),
        (int(np.argmin(outputs.trust_score)), "Least trusted (lowest trust score)"),
    ]
    seen: set[int] = set()
    selected: list[tuple[int, str]] = []
    for idx, category in candidates:
        if idx not in seen:
            selected.append((idx, category))
            seen.add(idx)
    return selected


def run_xai_pipeline(config: XAIConfig) -> XAIArtifacts:
    """Execute the full Module 6 Explainable AI pipeline.

    Args:
        config: The validated Explainable AI configuration.

    Returns:
        The full :class:`XAIArtifacts` bundle.
    """
    logger.info("Step 1/6: loading the explainer and test data...")
    explainer = LoanExplainer.from_config(config)
    X_processed, raw_test_df = load_test_data(config)
    figures_dir = config.resolve(config.reports.figures_dir)

    logger.info("Step 2/6: global explanations (SHAP ranking, dependence, PDP/ICE)...")
    rng = np.random.RandomState(config.seed)
    n_bg = min(config.global_explanations.n_background_samples, len(X_processed))
    bg_idx = rng.choice(len(X_processed), size=n_bg, replace=False)
    X_global = X_processed.iloc[bg_idx]

    shap_explanation = explainer.shap_explainer(X_global)
    explanation_reject = shap_explanation[:, :, 1]
    shap_values_global = np.asarray(explanation_reject.values)

    ranked_features = rank_global_feature_importance(shap_values_global, explainer.feature_names)

    plot_global_summary(shap_values_global, X_global, figures_dir)
    plot_beeswarm(explanation_reject, figures_dir)
    plot_shap_bar(explanation_reject, figures_dir)
    plot_global_feature_importance(ranked_features, figures_dir)
    for feature in ranked_features["feature"].head(_N_DEPENDENCE_PLOTS):
        plot_shap_dependence(feature, shap_values_global, X_global, figures_dir)

    n_pdp = min(config.global_explanations.n_pdp_ice_samples, len(X_processed))
    pdp_idx = rng.choice(len(X_processed), size=n_pdp, replace=False)
    X_pdp = X_processed.iloc[pdp_idx]
    pdp_ice = compute_pdp_ice_for_top_features(
        explainer,
        X_pdp,
        ranked_features,
        top_n=_N_PDP_ICE_PLOTS,
        grid_resolution=config.global_explanations.pdp_ice_grid_resolution,
    )
    for curves in pdp_ice.values():
        plot_pdp_ice(curves, figures_dir)

    logger.info("Step 3/6: feature interaction analysis...")
    n_int = min(config.interactions.n_interaction_samples, len(X_processed))
    int_idx = rng.choice(len(X_processed), size=n_int, replace=False)
    X_interactions = X_processed.iloc[int_idx]
    interaction_values = compute_shap_interaction_values(explainer, X_interactions)
    top_pairs = top_interacting_pairs(
        interaction_values, explainer.feature_names, top_k=config.interactions.top_n_pairs
    )
    interaction_text = interaction_summary_text(top_pairs)

    logger.info("Step 4/6: selecting illustrative example applicants...")
    example_indices = select_example_indices(explainer, raw_test_df)

    logger.info("Step 5/6: local explanations, counterfactuals, and natural language...")
    examples: list[ExampleApplicant] = []
    for i, (idx, category) in enumerate(example_indices):
        raw_row = raw_test_df.iloc[idx].to_dict()
        local = explain_local(explainer, raw_row, top_k=config.local_explanations.top_k_features)
        counterfactual = generate_counterfactual(explainer, raw_row, config.counterfactual)
        text = generate_local_explanation_text(local, counterfactual)
        examples.append(
            ExampleApplicant(
                category=category,
                raw_row=raw_row,
                local=local,
                counterfactual=counterfactual,
                text=text,
            )
        )

        plot_waterfall(
            explainer.shap_explainer(local.X_processed)[:, :, 1][0], figures_dir, f"waterfall_{i}"
        )
        plot_force(
            explainer.base_value_for_positive_class(),
            local.shap_values_reject,
            local.X_processed.iloc[0],
            figures_dir,
            f"force_plot_{i}",
        )
        if i == 0:
            plot_waterfall(
                explainer.shap_explainer(local.X_processed)[:, :, 1][0], figures_dir, "waterfall"
            )
            plot_force(
                explainer.base_value_for_positive_class(),
                local.shap_values_reject,
                local.X_processed.iloc[0],
                figures_dir,
                "force_plot",
            )

    example_X = pd.concat([e.local.X_processed for e in examples], ignore_index=True)
    example_shap = np.stack([e.local.shap_values_reject for e in examples])
    plot_decision(
        explainer.base_value_for_positive_class(),
        example_shap,
        example_X,
        explainer.feature_names,
        figures_dir,
        labels=[e.category for e in examples],
    )

    logger.info("Step 6/6: persisting outputs...")
    artifacts = XAIArtifacts(
        ranked_features=ranked_features,
        pdp_ice=pdp_ice,
        top_pairs=top_pairs,
        interaction_text=interaction_text,
        examples=examples,
    )
    persist_xai_artifacts(config, artifacts)
    logger.info("Module 6 (Explainable AI) completed successfully.")
    return artifacts


def generate_global_report(config: XAIConfig, artifacts: XAIArtifacts) -> str:
    """Render the Step 7 global explainability Markdown report."""
    lines = [
        "# Module 6 -- Global Explainability Report",
        "",
        "## Global feature ranking (mean |SHAP value|, impact on P(Rejected))",
        "",
        "| Rank | Feature | Mean |SHAP| | Mean signed SHAP |",
        "|---|---|---|---|",
    ]
    for row in artifacts.ranked_features.itertuples(index=False):
        lines.append(
            f"| {row.rank} | {row.feature} | {row.mean_abs_shap:.4f} | {row.mean_shap:+.4f} |"
        )
    lines += [
        "",
        "## Feature interactions",
        "",
        artifacts.interaction_text,
        "",
        "## Figures",
        "",
        f"See `{config.reports.figures_dir}/` for `global_summary.png`, `beeswarm.png`, "
        "`shap_bar.png`, `global_feature_importance.html`, SHAP dependence plots, and "
        "PDP+ICE plots for the top-ranked features.",
        "",
    ]
    return "\n".join(lines)


def generate_individual_report(artifacts: XAIArtifacts) -> str:
    """Render the Step 7 individual explanation Markdown report (all example applicants)."""
    lines = ["# Module 6 -- Individual Explanation Report", ""]
    for i, example in enumerate(artifacts.examples):
        local = example.local
        lines += [
            f"## Example {i + 1}: {example.category}",
            "",
            example.text,
            "",
            f"- Prediction: **{local.prediction}**",
            f"- P(Approved) = {local.proba_approve:.4f}, P(Rejected) = {local.proba_reject:.4f}",
            f"- Confidence: {local.confidence:.4f}",
            f"- Uncertainty score: {local.uncertainty_score:.4f}",
            f"- Trust score: {local.trust_score:.4f}",
            "",
            "### Local feature contribution table (top rows)",
            "",
            "| Feature | Contribution to approval | Processed value |",
            "|---|---|---|",
        ]
        for row in local.contributions.head(10).itertuples(index=False):
            lines.append(
                f"| {row.display_name} | {row.contribution_to_approval:+.4f} "
                f"| {row.processed_value:.4f} |"
            )
        lines.append("")
    return "\n".join(lines)


def generate_counterfactual_report(artifacts: XAIArtifacts) -> str:
    """Render the Step 7 counterfactual Markdown report (all example applicants)."""
    lines = ["# Module 6 -- Counterfactual Explanation Report", ""]
    for i, example in enumerate(artifacts.examples):
        cf = example.counterfactual
        lines.append(f"## Example {i + 1}: {example.category}")
        lines.append("")
        if cf.already_approved:
            lines.append(
                f"Already approved with P(Approved) = {cf.original_proba_approve:.4f} "
                f"(>= target {cf.target_proba_approve:.4f}). No recourse needed."
            )
            lines.append("")
            continue

        lines.append(
            f"Current P(Approved) = {cf.original_proba_approve:.4f}, "
            f"target = {cf.target_proba_approve:.4f}."
        )
        lines.append("")
        lines.append("### Single-feature options")
        lines.append("")
        for option in cf.single_feature_options:
            status = "achieved" if option.achieved else "not achievable within search bounds"
            lines.append(
                f"- {option.directions[0].capitalize()} **{option.display_names[0]}** from "
                f"{option.original_values[0]:.2f} to {option.suggested_values[0]:.2f} "
                f"({option.relative_change:+.1%} relative change) -> "
                f"P(Approved) = {option.resulting_proba_approve:.4f} ({status})"
            )
        if cf.combined_option is not None:
            combined = cf.combined_option
            changes = ", ".join(
                f"{d} {n} to {v:.2f}"
                for d, n, v in zip(
                    combined.directions,
                    combined.display_names,
                    combined.suggested_values,
                    strict=True,
                )
            )
            status = "achieved" if combined.achieved else "not achievable within search bounds"
            lines.append("")
            lines.append("### Combined option (no single feature sufficed alone)")
            lines.append(
                f"- {changes} -> P(Approved) = {combined.resulting_proba_approve:.4f} ({status})"
            )
        lines.append("")
    return "\n".join(lines)


def persist_xai_artifacts(config: XAIConfig, artifacts: XAIArtifacts) -> None:
    """Persist all Module 6 outputs: CSV, and the three Markdown reports.

    Args:
        config: The validated Explainable AI configuration.
        artifacts: The result of :func:`run_xai_pipeline`.
    """
    importance_path = config.resolve(config.reports.global_importance_path)
    importance_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts.ranked_features.to_csv(importance_path, index=False)
    logger.info("Saved global feature importance to %s", importance_path)

    global_report_path = config.resolve(config.reports.global_report_path)
    global_report_path.parent.mkdir(parents=True, exist_ok=True)
    global_report_path.write_text(generate_global_report(config, artifacts), encoding="utf-8")
    logger.info("Saved global explainability report to %s", global_report_path)

    individual_report_path = config.resolve(config.reports.individual_report_path)
    individual_report_path.write_text(generate_individual_report(artifacts), encoding="utf-8")
    logger.info("Saved individual explanation report to %s", individual_report_path)

    counterfactual_report_path = config.resolve(config.reports.counterfactual_report_path)
    counterfactual_report_path.write_text(
        generate_counterfactual_report(artifacts), encoding="utf-8"
    )
    logger.info("Saved counterfactual report to %s", counterfactual_report_path)

    interactions_report_path = config.resolve(config.reports.interactions_report_path)
    interactions_report_path.write_text(
        "# Module 6 -- Feature Interaction Report\n\n" + artifacts.interaction_text + "\n",
        encoding="utf-8",
    )
    logger.info("Saved interactions report to %s", interactions_report_path)
