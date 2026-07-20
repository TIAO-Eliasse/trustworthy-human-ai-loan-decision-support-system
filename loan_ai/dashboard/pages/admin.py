"""Page 8: Administration -- configuration, thresholds, and system logs.

Purely read-only: every value is loaded from an already-validated Pydantic
config or a file on disk. No control on this page can change model
behavior -- that would require editing a YAML file and restarting the app,
by design (configuration is version-controlled, not click-to-change).
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from loan_ai.dashboard import utils
from loan_ai.dashboard.components.cards import kpi_row, section_title

_LOG_PATH = Path(__file__).resolve().parents[3] / "logs" / "dashboard.log"


def render() -> None:
    st.title("Administration")

    dashboard_config = utils.get_dashboard_config()
    calibration_config = utils.get_calibration_config()
    human_ai_config = utils.get_human_ai_config()
    uncertainty_config = utils.get_uncertainty_config()

    section_title("System Overview")
    kpi_row(
        [
            ("Model version", dashboard_config.model_version_label, None),
            ("Random seed", str(dashboard_config.seed), "Shared across every module's config"),
            (
                "Calibration methods",
                ", ".join(calibration_config.calibration.methods),
                None,
            ),
        ]
    )

    section_title("Decision-Routing Thresholds (Module 5)")
    human_ai_business = human_ai_config.business_rules
    st.json(human_ai_business.model_dump())

    section_title("Confidence-Tier / Selective-Prediction Thresholds (Module 4)")
    thresholds_path = uncertainty_config.resolve(uncertainty_config.reports.thresholds_path)
    thresholds = utils.load_json_report(str(thresholds_path))
    kpi_row(
        [
            ("Auto threshold", f"{thresholds['auto_threshold']:.3f}", None),
            ("Human threshold", f"{thresholds['human_threshold']:.3f}", None),
            ("Overall error rate (val)", f"{thresholds['overall_error_rate']:.3f}", None),
        ]
    )

    section_title("Cost Model (Module 5)")
    st.json(human_ai_config.cost_model.model_dump())

    section_title("Bank Policies (Module 7)")
    for policy in utils.get_assistant_config().bank_policies:
        st.markdown(f"- **{policy.name}** ({policy.severity}): {policy.description}")

    section_title("Full Configuration Snapshots")
    with st.expander("XAI configuration"):
        st.json(_dump(utils.get_xai_config()))
    with st.expander("Human-AI Collaboration configuration"):
        st.json(_dump(human_ai_config))
    with st.expander("Calibration configuration"):
        st.json(_dump(calibration_config))
    with st.expander("Uncertainty configuration"):
        st.json(_dump(uncertainty_config))
    with st.expander("Model training configuration"):
        st.json(_dump(utils.get_model_training_config()))

    section_title("System Logs")
    _render_logs()


def _dump(config) -> dict:
    return config.model_dump(mode="json", exclude={"project_root"})


def _render_logs() -> None:
    if not _LOG_PATH.is_file():
        st.caption(
            "No log file yet -- interact with the app (e.g. run a prediction) "
            "to generate log entries."
        )
        return
    lines = _LOG_PATH.read_text(encoding="utf-8").splitlines()
    tail = "\n".join(lines[-200:])
    st.code(tail or "(log file is empty)", language=None)
