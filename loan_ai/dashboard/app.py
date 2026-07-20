"""Dashboard entry point.

Usage:
    streamlit run loan_ai/dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st

from loan_ai.dashboard import state
from loan_ai.dashboard.components.sidebar import render_sidebar_footer
from loan_ai.dashboard.navigation import build_navigation
from loan_ai.dashboard.theme import inject_css
from loan_ai.dashboard.utils import get_dashboard_config
from loan_ai.utils.logging import configure_logging

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
configure_logging(log_file=_PROJECT_ROOT / "logs" / "dashboard.log")


def main() -> None:
    dashboard_config = get_dashboard_config()
    st.set_page_config(
        page_title=dashboard_config.app_title,
        page_icon=":material/account_balance:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    state.init_session_state()
    st.markdown(inject_css(state.get_theme_mode()), unsafe_allow_html=True)

    navigation = build_navigation()
    render_sidebar_footer()
    navigation.run()


if __name__ == "__main__":
    main()
