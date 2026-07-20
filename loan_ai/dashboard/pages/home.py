"""Page 1: Home -- executive overview and system-wide KPIs.

Deliberately shows aggregate, population-level numbers only (no single
applicant) -- the entry point for understanding the *system*, before
working with any individual case.
"""

from __future__ import annotations

import streamlit as st

from loan_ai.dashboard import utils
from loan_ai.dashboard.components.cards import kpi_row, section_title

_ARCHITECTURE_DIAGRAM = """
Raw applicant data
      |
      v
[1] Data Engineering  ---->  cleaned, split, feature-engineered data
      |
      v
[2] Model Development  ---->  tuned + baseline Random Forest
      |
      v
[3] Probability Calibration  ---->  final production model (this system)
      |
      v
[4] Uncertainty Estimation  ---->  confidence / entropy / tree-disagreement
      |
      v
[5] Human-AI Collaboration  ---->  Automatic Approval / Rejection / Human / Senior Review
      |
      v
[6] Explainable AI  ---->  SHAP, counterfactuals, what-if
      |
      v
[7] AI Decision Assistant  ---->  template-based Q&A over the above (no LLM yet)
      |
      v
[8] Dashboard (this app)  ---->  presentation layer only, no new decision logic
"""

_RESPONSIBLE_AI_STEPS = [
    "**Calibrate** probabilities before trusting them for any decision (Module 3).",
    "**Quantify uncertainty** independently of confidence, to catch confidently-wrong "
    "cases (Module 4).",
    "**Route by expected cost + safety rules**, not raw confidence alone -- humans review "
    "the cases that matter (Module 5).",
    "**Explain every decision** with real SHAP attributions and actionable recourse, never "
    "a black box (Module 6).",
    "**Answer questions only from verified computations** -- no hallucination risk, even "
    "before an LLM is involved (Module 7).",
]


def render() -> None:
    dashboard_config = utils.get_dashboard_config()
    st.title(dashboard_config.app_title)
    st.caption(
        "A research-grade AI system for loan approval decisions, combining Machine "
        "Learning, Probability Calibration, Uncertainty Estimation, Human-AI "
        "Collaboration, Explainable AI, and an AI Decision Assistant."
    )

    section_title("Key Performance Indicators")
    calibration_config = utils.get_calibration_config()
    calibration_report = utils.load_json_report(
        str(calibration_config.resolve(calibration_config.reports.calibration_report_path))
    )
    decision_summary = utils.get_decision_summary()
    trust_scores = utils.get_test_set_trust_scores()

    kpi_row(
        [
            ("Model version", dashboard_config.model_version_label, "Official production model"),
            ("Calibration status", calibration_report["best_model_name"], "Selected by lowest ECE"),
            ("Mean trust score (test set)", f"{trust_scores.mean():.2f}", "0-1, higher is better"),
        ]
    )
    kpi_row(
        [
            (
                "Automation rate",
                f"{decision_summary['automation_rate']:.1%}",
                "Automatic Approval + Rejection",
            ),
            (
                "Human review rate",
                f"{decision_summary['human_intervention_rate']:.1%}",
                "Human + Senior Expert Review",
            ),
            (
                "Test-set ECE",
                f"{decision_summary['calibration_check']['ece']:.4f}",
                "Expected Calibration Error",
            ),
        ]
    )

    col1, col2 = st.columns([1.1, 1])
    with col1:
        section_title("System Architecture")
        st.code(_ARCHITECTURE_DIAGRAM, language=None)
    with col2:
        section_title("Responsible AI Workflow")
        for step in _RESPONSIBLE_AI_STEPS:
            st.markdown(f"- {step}")

    st.info(
        "This dashboard is a presentation layer only: every number shown comes from "
        "Modules 1-7's already-validated pipelines. No prediction, calibration, or "
        "routing logic is re-implemented here.",
        icon=":material/info:",
    )
