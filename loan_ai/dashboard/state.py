"""Session state: a single, typed place every page reads/writes shared context.

Streamlit reruns the whole script on every interaction, so anything that
must survive a rerun (the active applicant, prediction history, the chat
session id, reviewer decisions, the theme toggle) lives in
``st.session_state`` under the keys defined here -- never as a page-local
variable.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import streamlit as st

from loan_ai.dashboard.theme import LIGHT

SESSION_ID = "session_id"
SELECTED_APPLICANT = "selected_applicant"
PREDICTION_HISTORY = "prediction_history"
REVIEWER_DECISIONS = "reviewer_decisions"
THEME_MODE = "theme_mode"
CHAT_INPUT_NONCE = "chat_input_nonce"
CHAT_TRANSCRIPT = "chat_transcript"

_DEFAULTS: dict[str, Any] = {
    SELECTED_APPLICANT: None,
    PREDICTION_HISTORY: [],
    REVIEWER_DECISIONS: {},
    THEME_MODE: LIGHT,
    CHAT_INPUT_NONCE: 0,
    CHAT_TRANSCRIPT: [],
}


def init_session_state() -> None:
    """Ensure every session-state key this app relies on exists, exactly once per session."""
    if SESSION_ID not in st.session_state:
        st.session_state[SESSION_ID] = str(uuid.uuid4())
    for key, default in _DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default() if callable(default) else default


def get_session_id() -> str:
    """The stable session id used as the AI Assistant's conversation key."""
    return str(st.session_state[SESSION_ID])


def set_active_applicant(raw_applicant: dict[str, Any]) -> None:
    """Set the applicant every other page (Explanation, Uncertainty, Assistant) reads."""
    st.session_state[SELECTED_APPLICANT] = raw_applicant


def get_active_applicant() -> dict[str, Any] | None:
    return st.session_state.get(SELECTED_APPLICANT)


def record_prediction(raw_applicant: dict[str, Any], summary: dict[str, Any]) -> None:
    """Append one entry to this session's prediction history."""
    entry = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "applicant": raw_applicant,
        **summary,
    }
    st.session_state[PREDICTION_HISTORY].append(entry)


def get_prediction_history() -> list[dict[str, Any]]:
    return list(st.session_state.get(PREDICTION_HISTORY, []))


def record_reviewer_decision(applicant_key: str, decision: dict[str, Any]) -> None:
    st.session_state[REVIEWER_DECISIONS][applicant_key] = decision


def get_reviewer_decisions() -> dict[str, Any]:
    return dict(st.session_state.get(REVIEWER_DECISIONS, {}))


def append_chat_message(role: str, text: str) -> None:
    st.session_state[CHAT_TRANSCRIPT].append({"role": role, "text": text})


def get_chat_transcript() -> list[dict[str, str]]:
    return list(st.session_state.get(CHAT_TRANSCRIPT, []))


def clear_chat_transcript() -> None:
    st.session_state[CHAT_TRANSCRIPT] = []


def toggle_theme() -> None:
    from loan_ai.dashboard.theme import DARK
    from loan_ai.dashboard.theme import LIGHT as _LIGHT

    current = st.session_state[THEME_MODE]
    st.session_state[THEME_MODE] = _LIGHT if current == DARK else DARK


def get_theme_mode() -> str:
    return str(st.session_state.get(THEME_MODE, LIGHT))
