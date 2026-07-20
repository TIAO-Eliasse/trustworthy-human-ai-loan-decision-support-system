"""Page 2: Loan Prediction -- the entry point for a new applicant.

Deliberately reuses Module 7's tools (via ``AIDecisionAssistant.tool_router``)
rather than calling ``LoanExplainer`` methods directly -- the same
prediction/trust/risk/routing computation the AI Assistant page uses, so
the two pages can never disagree.
"""

from __future__ import annotations

import streamlit as st

from loan_ai.dashboard import state, utils
from loan_ai.dashboard.components.cards import decision_badge, kpi_row, section_title
from loan_ai.dashboard.components.forms import applicant_form
from loan_ai.dashboard.components.gauges import confidence_gauge, trust_gauge, uncertainty_gauge


def render() -> None:
    st.title("Loan Prediction")
    st.caption("Enter an applicant's information to get an instant, explainable decision.")

    defaults = state.get_active_applicant() or {}
    raw_applicant = applicant_form(defaults)

    if raw_applicant is None:
        if state.get_active_applicant() is not None:
            st.info(
                "Showing the most recent prediction for this session below.",
                icon=":material/info:",
            )
            _render_result(state.get_active_applicant())
        return

    errors = utils.validate_raw_applicant(raw_applicant)
    if errors:
        for error in errors:
            st.error(error)
        return

    state.set_active_applicant(raw_applicant)
    _render_result(raw_applicant)


def _render_result(raw_applicant: dict) -> None:
    assistant = utils.get_assistant()
    router = assistant.tool_router

    with st.spinner("Running the full decision pipeline..."):
        prediction = router.run_tool("prediction", raw_applicant)
        trust = router.run_tool("trust_score", raw_applicant)
        risk = router.run_tool("risk_analysis", raw_applicant)
        routing = router.run_tool("human_routing", raw_applicant)

    if not (prediction.success and trust.success and risk.success and routing.success):
        st.error("Could not compute a decision for this applicant. Please check the inputs.")
        return

    state.record_prediction(
        raw_applicant,
        {
            "prediction": prediction.data["prediction"],
            "proba_approve": prediction.data["proba_approve"],
            "confidence": prediction.data["confidence"],
            "trust_score": trust.data["trust_score"],
            "uncertainty_score": risk.data["uncertainty_score"],
            "decision_state": routing.data["decision_state"],
            "min_expected_cost": routing.data["min_expected_cost"],
            "triggered_business_rules": routing.data["triggered_business_rules"],
        },
    )

    section_title("Decision")
    col1, col2 = st.columns([1, 3])
    with col1:
        decision_badge(prediction.data["prediction"])
    with col2:
        decision_badge(routing.data["decision_state"])

    kpi_row(
        [
            ("Approval probability", f"{prediction.data['proba_approve']:.1%}", None),
            ("Confidence", f"{prediction.data['confidence']:.1%}", None),
            ("Risk category", risk.data["risk_band"].title(), "Based on composite uncertainty"),
        ]
    )

    theme_mode = state.get_theme_mode()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.plotly_chart(
            confidence_gauge(prediction.data["confidence"], theme_mode), use_container_width=True
        )
    with col2:
        st.plotly_chart(
            trust_gauge(trust.data["trust_score"], theme_mode), use_container_width=True
        )
    with col3:
        st.plotly_chart(
            uncertainty_gauge(risk.data["uncertainty_score"], theme_mode), use_container_width=True
        )

    with st.expander(f"Human-AI routing: {routing.data['decision_state']}", expanded=False):
        st.write(
            f"This application is routed to **{routing.data['decision_state']}** "
            f"(expected cost {routing.data['min_expected_cost']:.2f})."
        )
        if routing.data["triggered_business_rules"]:
            st.caption(
                "Triggered safety rule(s): " + ", ".join(routing.data["triggered_business_rules"])
            )

    st.caption(
        ":material/arrow_forward: Continue to **Decision Explanation** or "
        "**Uncertainty Analysis**, or ask the **AI Assistant**."
    )
