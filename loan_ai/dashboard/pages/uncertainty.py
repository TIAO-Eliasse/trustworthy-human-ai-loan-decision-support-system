"""Page 4: Uncertainty Analysis -- applicant-level gauges plus population-level diagnostics.

The population-level charts (risk-coverage, histograms, coverage-accuracy)
reuse Module 4's already-computed test-set CSVs -- never recomputed here.
"""

from __future__ import annotations

import streamlit as st

from loan_ai.dashboard import state, utils
from loan_ai.dashboard.components.cards import kpi_row, section_title
from loan_ai.dashboard.components.charts import (
    correctness_split_histogram,
    coverage_accuracy_chart,
    probability_vs_accuracy_chart,
    risk_coverage_chart,
)
from loan_ai.dashboard.components.gauges import confidence_gauge, trust_gauge, uncertainty_gauge


def render() -> None:
    st.title("Uncertainty Analysis")
    theme_mode = state.get_theme_mode()

    with st.expander("Why uncertainty matters", expanded=False):
        st.markdown(
            "A calibrated probability alone can still hide a confidently-wrong "
            "prediction. Entropy captures total predictive uncertainty; Random Forest "
            "tree-to-tree disagreement captures *epistemic* uncertainty specifically -- "
            "the model's own internal disagreement, invisible in the averaged "
            "probability alone."
        )

    raw_applicant = state.get_active_applicant()
    if raw_applicant is not None:
        _render_applicant_section(raw_applicant, theme_mode)
    else:
        st.info(
            "Select or predict an applicant on **Loan Prediction** to see applicant-level gauges.",
            icon=":material/info:",
        )

    st.divider()
    section_title("Population Diagnostics (Test Set)")
    _render_population_section(theme_mode)


def _render_applicant_section(raw_applicant: dict, theme_mode: str) -> None:
    local = utils.explain_applicant(raw_applicant)

    section_title("Applicant-Level Uncertainty")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.plotly_chart(confidence_gauge(local.confidence, theme_mode), use_container_width=True)
    with col2:
        st.plotly_chart(trust_gauge(local.trust_score, theme_mode), use_container_width=True)
    with col3:
        st.plotly_chart(
            uncertainty_gauge(local.uncertainty_score, theme_mode), use_container_width=True
        )

    outputs_row = utils.get_explainer_outputs(raw_applicant)
    kpi_row(
        [
            ("Entropy", f"{outputs_row.entropy[0]:.3f}", "Predictive entropy (nats)"),
            (
                "Voting disagreement",
                f"{outputs_row.voting_disagreement[0]:.3f}",
                "Fraction of trees in the minority",
            ),
            (
                "Prediction variance",
                f"{outputs_row.prediction_variance[0]:.3f}",
                "Variance of per-tree P(Rejected)",
            ),
        ]
    )


def _render_population_section(theme_mode: str) -> None:
    scores = utils.get_uncertainty_scores()
    uncertainty_config = utils.get_uncertainty_config()
    risk_coverage_df = utils.load_csv_report(
        str(uncertainty_config.resolve(uncertainty_config.reports.risk_coverage_results_path))
    )

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            correctness_split_histogram(
                scores["confidence"].to_numpy(),
                scores["correct"].to_numpy(),
                "Confidence Distribution",
                "Confidence",
                theme_mode,
            ),
            use_container_width=True,
        )
    with col2:
        st.plotly_chart(
            correctness_split_histogram(
                scores["uncertainty_score"].to_numpy(),
                scores["correct"].to_numpy(),
                "Uncertainty Distribution",
                "Composite uncertainty score",
                theme_mode,
            ),
            use_container_width=True,
        )

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(risk_coverage_chart(risk_coverage_df, theme_mode), use_container_width=True)
    with col2:
        st.plotly_chart(
            coverage_accuracy_chart(risk_coverage_df, theme_mode), use_container_width=True
        )

    section_title("Cost-Optimal Decision Threshold")
    thresholds_report = utils.get_uncertainty_thresholds()
    optimal_info = thresholds_report["optimal_threshold_info"]
    optimal_metrics = thresholds_report["optimal_threshold_test_metrics"]
    band = thresholds_report["uncertain_probability_band"]

    with st.expander("Why not just use 0.5?", expanded=False):
        st.markdown(
            "A naive 0.5 cutoff treats a false approval and a false rejection as "
            "equally costly. They aren't: this policy's cost model prices a false "
            f"approval at {optimal_info['cost_false_approval']:.1f}x a false rejection "
            "(approving a bad loan is worse than rejecting a good one). The threshold "
            "below is the one that actually minimizes total cost on validation data -- "
            "not accuracy, cost."
        )

    cost_reduction = 1 - optimal_info["optimal_total_cost"] / optimal_info["naive_total_cost"]
    kpi_row(
        [
            ("Optimal threshold", f"{optimal_info['optimal_threshold']:.3f}", "vs. naive 0.5"),
            (
                "Validation cost reduction",
                f"{cost_reduction:.0%}",
                f"{optimal_info['optimal_total_cost']:.0f} vs. "
                f"{optimal_info['naive_total_cost']:.0f}",
            ),
            (
                "Recall at optimal threshold",
                f"{optimal_metrics['recall']:.1%}",
                f"Accuracy {optimal_metrics['accuracy']:.1%} (trade-off)",
            ),
        ]
    )

    uncertain_band = (band["lower"], band["upper"]) if band["lower"] is not None else None
    col1, col2 = st.columns([2, 1])
    with col1:
        st.plotly_chart(
            probability_vs_accuracy_chart(
                scores["predicted_proba_positive"].to_numpy(),
                scores["correct_optimal_threshold"].to_numpy(),
                theme_mode,
                uncertain_band=uncertain_band,
            ),
            use_container_width=True,
        )
    with col2:
        if band["lower"] is not None:
            st.info(
                f"**Human zone**: P(Rejected) in [{band['lower']:.2f}, {band['upper']:.2f}] "
                f"-- accuracy stays below {band['min_acceptable_accuracy']:.0%} here, so this "
                "range (not a symmetric confidence cutoff) is where a human should decide.",
                icon=":material/info:",
            )
        else:
            st.caption("Every probability bin meets the acceptable accuracy floor.")
