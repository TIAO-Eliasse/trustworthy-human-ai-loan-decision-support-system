"""Data tables: prediction history, human review queue, policy evaluations."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


def prediction_history_table(history: list[dict[str, Any]]) -> None:
    if not history:
        st.caption("No predictions made yet in this session.")
        return
    rows = [
        {
            "Time": entry["timestamp"],
            "Prediction": entry.get("prediction"),
            "P(Approved)": f"{entry.get('proba_approve', 0):.1%}",
            "Trust score": f"{entry.get('trust_score', 0):.2f}",
            "Routing": entry.get("decision_state"),
        }
        for entry in reversed(history)
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def human_review_queue_table(df: pd.DataFrame) -> None:
    display = df.rename(
        columns={
            "loan_amount": "Loan amount (scaled)",
            "confidence": "Confidence",
            "uncertainty_score": "Uncertainty",
            "min_expected_cost": "Expected cost",
            "decision_state": "Routing",
        }
    )
    st.dataframe(display, use_container_width=True, hide_index=True)


def policy_evaluation_table(evaluations: list[dict[str, Any]]) -> None:
    rows = [
        {
            "Policy": e["name"],
            "Description": e["description"],
            "Value": f"{e['metric_value']:.2f}",
            "Threshold": f"{e['operator']} {e['threshold']}",
            "Status": "Pass" if e["passed"] else "Fail",
            "Severity": e["severity"],
        }
        for e in evaluations
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def reviewer_decisions_table(decisions: dict[str, Any]) -> None:
    if not decisions:
        st.caption("No reviewer decisions recorded yet.")
        return
    rows = [
        {
            "Applicant": key,
            "Decision": value["decision"],
            "Note": value.get("note", ""),
            "Time": value["timestamp"],
        }
        for key, value in decisions.items()
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
