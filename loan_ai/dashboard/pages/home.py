"""Page 1: Home -- app introduction and page directory.

Deliberately minimal: an end user (loan officer) first needs to know what
this tool is and where to go, not internal model-governance numbers -- see
``navigation.py`` for why Model Performance/Administration are not part of
this build.
"""

from __future__ import annotations

import streamlit as st

from loan_ai.dashboard import utils
from loan_ai.dashboard.components.cards import kpi_row, section_title

_PAGE_DIRECTORY = [
    (
        ":material/request_quote:",
        "Loan Prediction",
        "Enter an applicant's information and get an instant, calibrated approval decision.",
    ),
    (
        ":material/search_insights:",
        "Decision Explanation",
        "See why: feature contributions, counterfactual recourse, and what-if simulation "
        "for the selected applicant.",
    ),
    (
        ":material/analytics:",
        "Uncertainty Analysis",
        "Confidence and trust for the selected applicant, alongside population-level "
        "reliability diagnostics.",
    ),
    (
        ":material/gavel:",
        "Human Review",
        "The queue of applications routed to a human or senior expert, with tools to "
        "record a reviewer decision.",
    ),
    (
        ":material/forum:",
        "AI Assistant",
        "Ask questions about the selected applicant's decision in plain language, "
        "answered only from verified computations.",
    ),
]


def render() -> None:
    dashboard_config = utils.get_dashboard_config()
    st.title(dashboard_config.app_title)
    st.caption(
        "A research-grade AI system for loan approval decisions, combining Machine "
        "Learning, Probability Calibration, Uncertainty Estimation, Human-AI "
        "Collaboration, Explainable AI, and an AI Decision Assistant."
    )

    with st.expander("Problem Statement", expanded=True):
        st.markdown(
            "- Banks must decide, at scale, whether to approve or reject a loan -- "
            "and the cost is asymmetric: an approved bad loan is a realized loss; "
            "a wrongly rejected applicant is lost business the bank must justify.\n"
            "- AI models are uncertain -- they can be wrong, sometimes confidently "
            "wrong -- and a single accuracy number never says which decisions to "
            "actually trust.\n"
            "- Because of that uncertainty, a human must intervene in some cases -- "
            "which is exactly why this system is built for **Human-AI "
            "Collaboration**, not full automation."
        )

    with st.expander("Objectives", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Main objective**")
            st.markdown(
                "Build a Human-AI Collaboration system that helps banks make loan "
                "approval decisions -- automating what the model can prove it gets "
                "right, and routing the rest to a human reviewer."
            )
        with col2:
            st.markdown("**Specific objectives**")
            st.markdown(
                "1. Train and compare classification models on real loan-application "
                "data\n"
                "2. Determine the model's uncertainty zone -- where it can and "
                "cannot be trusted\n"
                "3. Build the Human-AI Collaboration system that routes each "
                "decision accordingly"
            )

    kpi_row(
        [
            ("Cost reduction vs. naive threshold", "66%", "cost-optimal vs. 0.5 cutoff"),
            ("Selective accuracy, automated decisions", "100%", "Adaptive Routing policy"),
            ("Automation rate", "6.9%", "rest routed to a human reviewer"),
        ]
    )

    section_title("Where to go")
    columns = st.columns(2)
    for index, (icon, title, description) in enumerate(_PAGE_DIRECTORY):
        with columns[index % 2], st.container(border=True):
            st.markdown(f"{icon} **{title}**")
            st.caption(description)
