"""Gauge charts (confidence, trust, uncertainty) via Plotly indicators."""

from __future__ import annotations

import plotly.graph_objects as go

from loan_ai.dashboard.theme import BRAND_COLORS, plotly_template


def _gauge(
    value: float,
    title: str,
    theme_mode: str,
    color_stops: list[tuple[float, float, str]],
    needle_color: str,
) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(value * 100, 1),
            number={"suffix": "%"},
            title={"text": title, "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": needle_color, "thickness": 0.28},
                "steps": [
                    {"range": [lo * 100, hi * 100], "color": color} for lo, hi, color in color_stops
                ],
                "threshold": {
                    "line": {"color": needle_color, "width": 3},
                    "thickness": 0.85,
                    "value": round(value * 100, 1),
                },
            },
        )
    )
    fig.update_layout(
        template=plotly_template(theme_mode),
        height=260,
        margin={"l": 30, "r": 30, "t": 50, "b": 10},
    )
    return fig


def confidence_gauge(value: float, theme_mode: str) -> go.Figure:
    """Gauge for the model's confidence score -- higher is unambiguously better."""
    stops = [(0.0, 0.5, "#f4d3d0"), (0.5, 0.75, "#fbe7c6"), (0.75, 1.0, "#c9e8d6")]
    return _gauge(value, "Confidence", theme_mode, stops, BRAND_COLORS["primary"])


def trust_gauge(value: float, theme_mode: str) -> go.Figure:
    """Gauge for the composite trust score -- higher is unambiguously better."""
    stops = [(0.0, 0.4, "#f4d3d0"), (0.4, 0.7, "#fbe7c6"), (0.7, 1.0, "#c9e8d6")]
    return _gauge(value, "Trust Score", theme_mode, stops, BRAND_COLORS["success"])


def uncertainty_gauge(value: float, theme_mode: str) -> go.Figure:
    """Gauge for the composite uncertainty score -- here, higher is worse (inverted colors)."""
    stops = [(0.0, 0.35, "#c9e8d6"), (0.35, 0.65, "#fbe7c6"), (0.65, 1.0, "#f4d3d0")]
    return _gauge(value, "Uncertainty", theme_mode, stops, BRAND_COLORS["warning"])
