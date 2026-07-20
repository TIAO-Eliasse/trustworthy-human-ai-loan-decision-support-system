"""Page 6: AI Assistant -- a professional chat interface over Module 7.

No external LLM: every answer comes from ``AIDecisionAssistant.ask()``,
which is entirely template-based (see loan_ai/assistant/templates.py). The
chat transcript shown here mirrors what was sent/received; the assistant's
own ``ConversationMemory`` (keyed by this session's id) is the source of
truth for the applicant context used to answer.
"""

from __future__ import annotations

import streamlit as st

from loan_ai.dashboard import state, utils

_SUGGESTED_QUESTIONS = [
    "Why was this application rejected?",
    "Which features contributed the most?",
    "What is the trust score?",
    "Why was this application sent to a human expert?",
    "What could the applicant improve?",
    "Summarize the decision.",
]


def render() -> None:
    st.title("AI Assistant")
    st.caption(
        "Template-based Q&A over the prediction, SHAP explanation, counterfactuals, trust "
        "score, and bank policy -- no external LLM is used yet (see Module 7)."
    )

    raw_applicant = state.get_active_applicant()
    if raw_applicant is None:
        st.warning(
            "Select or predict an applicant first, on the **Loan Prediction** page.",
            icon=":material/warning:",
        )
        return

    with st.expander("Active applicant", expanded=False):
        for field, value in raw_applicant.items():
            st.caption(f"{field}: {value}")

    st.markdown("**Suggested questions**")
    cols = st.columns(3)
    clicked_question = None
    for i, question in enumerate(_SUGGESTED_QUESTIONS):
        if cols[i % 3].button(question, key=f"suggested_{i}", use_container_width=True):
            clicked_question = question

    for message in state.get_chat_transcript():
        with st.chat_message(message["role"]):
            st.markdown(message["text"])

    typed_question = st.chat_input("Ask about this applicant's decision...")
    question = clicked_question or typed_question

    if question:
        _ask(raw_applicant, question)
        st.rerun()

    if st.button("Clear conversation"):
        state.clear_chat_transcript()
        st.rerun()


def _ask(raw_applicant: dict, question: str) -> None:
    assistant = utils.get_assistant()
    state.append_chat_message("user", question)
    with st.spinner("Thinking..."):
        response = assistant.ask(state.get_session_id(), question, raw_applicant=raw_applicant)
    state.append_chat_message("assistant", response.text)
