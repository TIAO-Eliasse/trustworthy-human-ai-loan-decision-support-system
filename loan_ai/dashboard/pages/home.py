"""Page 1: Home -- app introduction and page directory.

Deliberately minimal: an end user (loan officer) first needs to know what
this tool is and where to go, not internal model-governance numbers -- see
``navigation.py`` for why Model Performance/Administration are not part of
this build.
"""

from __future__ import annotations

import streamlit as st

from loan_ai.dashboard import utils
from loan_ai.dashboard.components.cards import section_title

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

    section_title("Where to go")
    columns = st.columns(2)
    for index, (icon, title, description) in enumerate(_PAGE_DIRECTORY):
        with columns[index % 2], st.container(border=True):
            st.markdown(f"{icon} **{title}**")
            st.caption(description)
