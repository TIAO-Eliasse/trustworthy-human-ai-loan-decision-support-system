"""Declares the pages via ``st.navigation``/``st.Page`` (the modern,
explicit API) rather than Streamlit's filename-based ``pages/`` auto-discovery
-- every page is a plain, directly-testable Python function.

Only end-user-facing pages are wired here. Model governance/administration
pages are intentionally not part of this build -- a loan officer using this
tool does not need visibility into model internals or system configuration.
"""

from __future__ import annotations

import streamlit as st

from loan_ai.dashboard.pages import (
    assistant,
    explanations,
    home,
    human_review,
    prediction,
    uncertainty,
)


def build_navigation() -> st.navigation:
    """Construct the sidebar navigation with all pages, grouped logically."""
    pages = [
        st.Page(
            home.render, title="Home", icon=":material/home:", url_path="home", default=True
        ),
        st.Page(
            prediction.render,
            title="Loan Prediction",
            icon=":material/request_quote:",
            url_path="prediction",
        ),
        st.Page(
            explanations.render,
            title="Decision Explanation",
            icon=":material/search_insights:",
            url_path="explanation",
        ),
        st.Page(
            uncertainty.render,
            title="Uncertainty Analysis",
            icon=":material/analytics:",
            url_path="uncertainty",
        ),
        st.Page(
            human_review.render,
            title="Human Review",
            icon=":material/gavel:",
            url_path="human-review",
        ),
        st.Page(
            assistant.render, title="AI Assistant", icon=":material/forum:", url_path="assistant"
        ),
    ]
    return st.navigation(pages)
