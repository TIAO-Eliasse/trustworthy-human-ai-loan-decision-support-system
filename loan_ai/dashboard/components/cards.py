"""Metric cards, decision badges, and section headers -- the basic visual
vocabulary reused across every page.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from loan_ai.dashboard.theme import decision_color


def section_title(text: str) -> None:
    st.markdown(f'<div class="lds-section-title">{text}</div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, caption: str | None = None) -> None:
    """A single styled metric card (label / big value / small caption)."""
    caption_html = f'<div class="lds-metric-caption">{caption}</div>' if caption else ""
    st.markdown(
        f"""
        <div class="lds-card">
            <div class="lds-metric-label">{label}</div>
            <div class="lds-metric-value">{value}</div>
            {caption_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_row(metrics: list[tuple[str, str, str | None]]) -> None:
    """A row of metric cards, one per ``(label, value, caption)`` tuple."""
    columns = st.columns(len(metrics))
    for column, (label, value, caption) in zip(columns, metrics, strict=True):
        with column:
            metric_card(label, value, caption)


def decision_badge(label: str) -> None:
    """A colored pill badge for a prediction/decision-state label."""
    color = decision_color(label)
    st.markdown(
        f'<span class="lds-badge" style="background-color: {color};">{label}</span>',
        unsafe_allow_html=True,
    )


def info_card(title: str, body_html: str) -> None:
    """A generic card with a bold title and arbitrary HTML body."""
    st.markdown(
        f"""
        <div class="lds-card">
            <div class="lds-metric-label">{title}</div>
            <div>{body_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def policy_status_card(all_passed: bool, blocking_failures: list[str]) -> None:
    if all_passed:
        info_card(
            "Bank policy status", '<span style="color:#1e8e5a;">✔ All policies satisfied</span>'
        )
    elif blocking_failures:
        failures = ", ".join(blocking_failures)
        info_card(
            "Bank policy status",
            f'<span style="color:#c0392b;">✘ Blocking failure(s): {failures}</span>',
        )
    else:
        info_card(
            "Bank policy status",
            '<span style="color:#c98a1d;">⚠ Non-blocking policy warning(s)</span>',
        )


def render_kpis_from_dict(items: dict[str, Any]) -> None:
    """Convenience: render a flat ``{label: value}`` dict as a KPI row."""
    kpi_row([(label, str(value), None) for label, value in items.items()])
