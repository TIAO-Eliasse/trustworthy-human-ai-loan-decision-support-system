"""Page 3: Decision Explanation -- why the active applicant got this decision.

Every visualization here reuses Module 6's already-computed SHAP values and
counterfactual search -- nothing is recomputed with different logic. Laid
out densely (small charts, side by side, long text behind expanders) so the
page needs minimal scrolling, in the spirit of a BI dashboard rather than a
report.
"""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

from loan_ai.dashboard import state, utils
from loan_ai.dashboard.components.cards import section_title
from loan_ai.dashboard.components.charts import (
    feature_contribution_bar_chart,
    shap_force_html,
    shap_waterfall_chart,
    what_if_comparison_chart,
)
from loan_ai.dashboard.components.forms import what_if_form
from loan_ai.xai.natural_language import generate_local_explanation_text


def render() -> None:
    st.title("Decision Explanation")

    raw_applicant = state.get_active_applicant()
    if raw_applicant is None:
        st.warning(
            "Select or predict an applicant first, on the **Loan Prediction** page.",
            icon=":material/warning:",
        )
        return

    theme_mode = state.get_theme_mode()
    local = utils.explain_applicant(raw_applicant)
    counterfactual = utils.get_counterfactual(raw_applicant)

    with st.expander("Read explanation in plain language", expanded=False):
        st.markdown(generate_local_explanation_text(local, counterfactual))

    section_title("SHAP Explanation")
    display_names = local.contributions["display_name"].tolist()
    shap_values = -local.contributions[
        "contribution_to_approval"
    ].to_numpy()  # back to Rejected-class SHAP
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            shap_waterfall_chart(
                local.base_value_reject, shap_values, display_names, top_n=8, theme_mode=theme_mode
            ),
            use_container_width=True,
        )
    with col2:
        html = shap_force_html(
            local.base_value_reject, local.shap_values_reject, local.X_processed.iloc[0]
        )
        components.html(html, height=110, scrolling=True)
        st.plotly_chart(
            feature_contribution_bar_chart(
                [f.__dict__ for f in local.top_positive_features],
                [f.__dict__ for f in local.top_negative_features],
                theme_mode,
            ),
            use_container_width=True,
        )

    with st.expander("See exact contribution values", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Positive (helped approval)**")
            for feature in local.top_positive_features:
                st.markdown(f"- {feature.display_name}: `+{feature.contribution_to_approval:.4f}`")
        with col2:
            st.markdown("**Negative (hurt approval)**")
            for feature in local.top_negative_features:
                st.markdown(f"- {feature.display_name}: `{feature.contribution_to_approval:.4f}`")

    section_title("Counterfactual Explanation")
    _render_counterfactual(counterfactual)

    section_title("What-If Simulation")
    overrides = what_if_form(raw_applicant)
    if overrides:
        result = utils.run_what_if(raw_applicant, overrides)
        col1, col2 = st.columns([2, 1])
        with col1:
            st.plotly_chart(
                what_if_comparison_chart(
                    result.baseline.proba_approve, result.modified.proba_approve, theme_mode
                ),
                use_container_width=True,
            )
        with col2:
            st.metric(
                "P(Approved) change",
                f"{result.modified.proba_approve:.1%}",
                delta=f"{result.proba_approve_delta:+.1%}",
            )
            st.caption(
                f"Trust score change: {result.trust_score_delta:+.2f}  \n"
                f"Uncertainty change: {result.uncertainty_score_delta:+.2f}"
            )


def _render_counterfactual(counterfactual) -> None:
    if counterfactual.already_approved:
        st.success(
            "This applicant is already approved with a healthy margin -- no recourse needed."
        )
        return

    achieved = [o for o in counterfactual.single_feature_options if o.achieved]
    if achieved:
        best = achieved[0]
        st.info(
            f"**Minimal change**: {best.directions[0]} **{best.display_names[0]}** from "
            f"{best.original_values[0]:,.0f} to {best.suggested_values[0]:,.0f} "
            f"({best.relative_change:+.0%}) -> P(Approved) = {best.resulting_proba_approve:.1%}",
            icon=":material/flag:",
        )
    with st.expander("All single-feature options", expanded=False):
        for option in counterfactual.single_feature_options:
            status = "achieved" if option.achieved else "not achievable"
            st.markdown(
                f"- {option.directions[0]} **{option.display_names[0]}** by "
                f"{option.relative_change:+.0%} -> "
                f"P(Approved) = {option.resulting_proba_approve:.1%} ({status})"
            )
