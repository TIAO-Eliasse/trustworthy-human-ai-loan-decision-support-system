"""Page 5: Human Review -- this session's live reviewer queue.

Populated exclusively from applicants submitted through Loan Prediction during the
current browser session and routed to Human/Senior Expert Review by the exact same
``AIDecisionAssistant.tool_router`` Loan Prediction already used -- never a pre-computed
test-set sample standing in for "cases pending review". A fresh session therefore starts
with an empty queue, same as a real deployment would: nothing to review until an
applicant has actually been submitted.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from loan_ai.dashboard import state
from loan_ai.dashboard.components.cards import kpi_row, section_title
from loan_ai.dashboard.components.tables import human_review_queue_table, reviewer_decisions_table

_DECISIONS_LOG_PATH = Path(__file__).resolve().parents[3] / "reports" / "human_review_decisions.csv"

_REVIEW_STATES = {"Human Review", "Senior Expert Review"}


def render() -> None:
    st.title("Human Review Queue")
    st.caption(
        "Applicants from this session routed to a human, ranked by decision state and "
        "expected cost. Submit an applicant on Loan Prediction to add it here."
    )

    queue = _build_queue()

    kpi_row(
        [
            ("Cases pending review", str(len(queue)), None),
            (
                "Senior Expert Review",
                str(sum(1 for case in queue if case["decision_state"] == "Senior Expert Review")),
                None,
            ),
            ("Reviewed this session", str(len(state.get_reviewer_decisions())), None),
        ]
    )

    section_title("Queue")
    if not queue:
        st.info(
            "No cases in the queue yet. Submit an applicant on **Loan Prediction** -- "
            "any case routed to Human or Senior Expert Review will appear here.",
            icon=":material/info:",
        )
        return

    display = pd.DataFrame(
        [
            {
                "applicant_key": case["applicant_key"],
                "decision_state": case["decision_state"],
                "confidence": case["confidence"],
                "uncertainty_score": case["uncertainty_score"],
                "min_expected_cost": case["min_expected_cost"],
            }
            for case in queue
        ]
    )
    human_review_queue_table(display)

    section_title("Review a Case")
    selected_key = st.selectbox("Select a case by ID", [case["applicant_key"] for case in queue])
    _render_case(selected_key, queue)

    st.divider()
    section_title("Recorded Decisions (This Session)")
    reviewer_decisions_table(state.get_reviewer_decisions())


def _build_queue() -> list[dict[str, Any]]:
    history = state.get_prediction_history()
    queue = [
        {**entry, "applicant_key": str(index)}
        for index, entry in enumerate(history)
        if entry["decision_state"] in _REVIEW_STATES
    ]
    queue.sort(
        key=lambda case: (
            case["decision_state"] != "Senior Expert Review",
            -case["min_expected_cost"],
        )
    )
    return queue


def _render_case(applicant_key: str, queue: list[dict[str, Any]]) -> None:
    case = next(c for c in queue if c["applicant_key"] == applicant_key)
    raw_applicant = case["applicant"]

    st.markdown(
        f"**{case['decision_state']}** · Confidence {case['confidence']:.1%} · "
        f"Uncertainty {case['uncertainty_score']:.2f} · "
        f"Expected cost {case['min_expected_cost']:.2f}"
    )
    if case["triggered_business_rules"]:
        st.caption("Triggered rules: " + ", ".join(case["triggered_business_rules"]))
    with st.expander("Applicant fields", expanded=False):
        for field, value in raw_applicant.items():
            st.caption(f"{field}: {value}")

    if st.button(
        "Load this applicant into Explanation / Uncertainty / Assistant",
        key=f"load_{applicant_key}",
    ):
        state.set_active_applicant(raw_applicant)
        st.success(
            "Active applicant updated -- open Decision Explanation, "
            "Uncertainty Analysis, or AI Assistant."
        )

    note = st.text_input("Reviewer note (optional)", key=f"note_{applicant_key}")
    col1, col2, col3 = st.columns(3)
    decision = None
    if col1.button("Approve", key=f"approve_{applicant_key}", type="primary"):
        decision = "Approved"
    if col2.button("Reject", key=f"reject_{applicant_key}"):
        decision = "Rejected"
    if col3.button("Request more information", key=f"more_info_{applicant_key}"):
        decision = "More information requested"

    if decision is not None:
        _save_decision(applicant_key, decision, note)
        st.success(f"Recorded: {decision}")


def _save_decision(applicant_key: str, decision: str, note: str) -> None:
    timestamp = datetime.now(UTC).isoformat(timespec="seconds")
    record = {"decision": decision, "note": note, "timestamp": timestamp}
    state.record_reviewer_decision(applicant_key, record)

    _DECISIONS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{"applicant_key": applicant_key, **record}])
    row.to_csv(_DECISIONS_LOG_PATH, mode="a", header=not _DECISIONS_LOG_PATH.exists(), index=False)
