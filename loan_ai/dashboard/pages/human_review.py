"""Page 5: Human Review -- the reviewer queue for Module 5's escalated decisions.

Reads Module 5's already-computed routing results (never recomputed here)
joined with the reconstructed raw applicant fields for readability, and
lets a reviewer record a decision per case.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from loan_ai.dashboard import state, utils
from loan_ai.dashboard.components.cards import kpi_row, section_title
from loan_ai.dashboard.components.tables import reviewer_decisions_table

_DECISIONS_LOG_PATH = Path(__file__).resolve().parents[3] / "reports" / "human_review_decisions.csv"

_REVIEW_STATES = {"Human Review", "Senior Expert Review"}


def render() -> None:
    st.title("Human Review Queue")
    st.caption(
        "Applications Module 5 routed to a human, ranked by decision state and expected cost."
    )

    routing_df = utils.get_routing_results().reset_index(drop=True)
    raw_df = utils.get_raw_test_data().reset_index(drop=True)
    queue = routing_df[routing_df["decision_state"].isin(_REVIEW_STATES)].copy()
    queue["applicant_key"] = queue.index.astype(str)

    kpi_row(
        [
            ("Cases pending review", str(len(queue)), None),
            (
                "Senior Expert Review",
                str((queue["decision_state"] == "Senior Expert Review").sum()),
                None,
            ),
            ("Reviewed this session", str(len(state.get_reviewer_decisions())), None),
        ]
    )

    section_title("Queue")
    display = queue[
        ["applicant_key", "decision_state", "confidence", "uncertainty_score", "min_expected_cost"]
    ].rename(
        columns={
            "applicant_key": "ID",
            "decision_state": "Routing reason",
            "confidence": "Confidence",
            "uncertainty_score": "Uncertainty",
            "min_expected_cost": "Expected cost",
        }
    )
    st.dataframe(display, use_container_width=True, hide_index=True)

    section_title("Review a Case")
    if queue.empty:
        st.caption("No cases in the queue.")
        return

    selected_key = st.selectbox("Select a case by ID", queue["applicant_key"].tolist())
    _render_case(selected_key, queue, raw_df)

    st.divider()
    section_title("Recorded Decisions (This Session)")
    reviewer_decisions_table(state.get_reviewer_decisions())


def _render_case(applicant_key: str, queue: pd.DataFrame, raw_df: pd.DataFrame) -> None:
    row = queue.loc[queue["applicant_key"] == applicant_key].iloc[0]
    raw_applicant = raw_df.iloc[int(applicant_key)].to_dict()

    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("**Applicant fields**")
        for field, value in raw_applicant.items():
            st.caption(f"{field}: {value}")
    with col2:
        st.markdown("**Routing detail**")
        st.write(f"Routing reason: **{row['decision_state']}**")
        st.write(f"Confidence: {row['confidence']:.1%}")
        st.write(f"Uncertainty score: {row['uncertainty_score']:.2f}")
        st.write(f"Expected cost: {row['min_expected_cost']:.2f}")
        triggered = [
            c.replace("rule_", "").replace("_triggered", "")
            for c in queue.columns
            if c.startswith("rule_") and row[c]
        ]
        if triggered:
            st.write("Triggered rules: " + ", ".join(triggered))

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
