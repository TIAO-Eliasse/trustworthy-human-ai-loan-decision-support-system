"""Sidebar content rendered below Streamlit's own navigation list: the
active-applicant summary and the theme toggle -- the two pieces of global
context every page should be able to see at a glance.
"""

from __future__ import annotations

import streamlit as st

from loan_ai.dashboard import state
from loan_ai.dashboard.theme import DARK, LIGHT


def render_sidebar_footer() -> None:
    st.sidebar.divider()

    applicant = state.get_active_applicant()
    st.sidebar.markdown("**Active applicant**")
    if applicant is None:
        st.sidebar.caption("None selected -- start on Loan Prediction or Human Review.")
    else:
        st.sidebar.caption(
            f"Income {applicant['income_annum']:,.0f} | Loan {applicant['loan_amount']:,.0f} "
            f"| Term {applicant['loan_term']:.0f}y"
        )

    st.sidebar.markdown("**Session**")
    st.sidebar.caption(f"{len(state.get_prediction_history())} prediction(s) this session")

    is_dark = state.get_theme_mode() == DARK
    toggled = st.sidebar.toggle("Dark mode", value=is_dark)
    new_mode = DARK if toggled else LIGHT
    if new_mode != state.get_theme_mode():
        st.session_state[state.THEME_MODE] = new_mode
        st.rerun()
