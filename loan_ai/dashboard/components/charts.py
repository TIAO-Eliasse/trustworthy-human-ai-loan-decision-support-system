"""Interactive Plotly charts shared across pages.

Every function takes plain arrays/DataFrames already computed elsewhere
(never re-fits a model or recomputes a metric) and returns a ``go.Figure``
using the theme-matched template from ``theme.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from loan_ai.dashboard.theme import BRAND_COLORS, plotly_template


def _bin_by_value(value: np.ndarray, correct: np.ndarray, n_bins: int) -> pd.DataFrame:
    """Equal-width binning of a continuous value against accuracy.

    A deliberate, self-contained copy of
    ``loan_ai.uncertainty.plots.bin_by_value`` (pure numpy/pandas, no
    business logic) -- kept local rather than imported so this "pure
    plotting" component never pulls in Module 4's heavier import chain
    (``plotly.subplots``, ``loan_ai.calibration.utils``, ...) into the
    deployed dashboard.
    """
    value = np.asarray(value, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(value.min(), value.max(), n_bins + 1)
    bin_idx = np.clip(np.digitize(value, edges[1:-1], right=True), 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        mask = bin_idx == b
        if not mask.any():
            continue
        rows.append(
            {
                "bin_center": (edges[b] + edges[b + 1]) / 2,
                "count": int(mask.sum()),
                "mean_value": float(value[mask].mean()),
                "accuracy": float(correct[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def probability_vs_accuracy_chart(
    y_proba_positive: np.ndarray,
    correct: np.ndarray,
    theme_mode: str,
    uncertain_band: tuple[float, float] | None = None,
    n_bins: int = 10,
) -> go.Figure:
    """Binned raw P(Rejected) vs. accuracy -- unfolded, unlike a confidence chart,
    so asymmetric difficulty around the decision boundary is visible."""
    stats = _bin_by_value(np.asarray(y_proba_positive), np.asarray(correct), n_bins)
    fig = go.Figure(
        go.Scatter(
            x=stats["mean_value"],
            y=stats["accuracy"],
            mode="lines+markers",
            marker={"size": 8 + 12 * stats["count"] / stats["count"].max()},
            line={"color": BRAND_COLORS["accent"]},
        )
    )
    if uncertain_band is not None:
        fig.add_vrect(
            x0=uncertain_band[0],
            x1=uncertain_band[1],
            fillcolor=BRAND_COLORS["warning"],
            opacity=0.15,
            line_width=0,
            annotation_text="Human zone",
            annotation_position="top left",
        )
    fig.update_layout(
        title="Predicted Probability vs. Accuracy",
        xaxis_title="Mean predicted P(Rejected) (bin)",
        yaxis_title="Accuracy (bin)",
        yaxis_range=[0, 1.05],
        template=plotly_template(theme_mode),
        height=320,
        margin={"t": 40, "b": 40},
    )
    return fig


def risk_coverage_chart(df: pd.DataFrame, theme_mode: str) -> go.Figure:
    curve = df.dropna(subset=["risk"]).sort_values("coverage")
    fig = go.Figure(
        go.Scatter(x=curve["coverage"], y=curve["risk"], mode="lines", line={"width": 3})
    )
    fig.update_layout(
        title="Risk-Coverage Curve",
        xaxis_title="Coverage",
        yaxis_title="Risk (error rate among retained)",
        template=plotly_template(theme_mode),
        height=260,
        margin={"t": 40, "b": 40},
    )
    return fig


def coverage_accuracy_chart(df: pd.DataFrame, theme_mode: str) -> go.Figure:
    column = "selective_accuracy" if "selective_accuracy" in df.columns else "accuracy"
    curve = df.dropna(subset=[column]).sort_values("coverage")
    fig = go.Figure(
        go.Scatter(x=curve["coverage"], y=curve[column], mode="lines", line={"width": 3})
    )
    fig.update_layout(
        title="Coverage vs. Accuracy",
        xaxis_title="Coverage",
        yaxis_title="Selective accuracy",
        template=plotly_template(theme_mode),
        height=260,
        margin={"t": 40, "b": 40},
    )
    return fig


def histogram_chart(
    values: np.ndarray, title: str, x_title: str, theme_mode: str, color: str | None = None
) -> go.Figure:
    fig = go.Figure(go.Histogram(x=values, marker_color=color or BRAND_COLORS["primary"]))
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title="Count",
        template=plotly_template(theme_mode),
        height=260,
        margin={"t": 40, "b": 40},
    )
    return fig


def correctness_split_histogram(
    values: np.ndarray, correct: np.ndarray, title: str, x_title: str, theme_mode: str
) -> go.Figure:
    correct = np.asarray(correct, dtype=bool)
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=values[correct], name="Correct", opacity=0.65, marker_color=BRAND_COLORS["success"]
        )
    )
    fig.add_trace(
        go.Histogram(
            x=values[~correct], name="Incorrect", opacity=0.65, marker_color=BRAND_COLORS["danger"]
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title="Count",
        barmode="overlay",
        template=plotly_template(theme_mode),
        height=260,
        margin={"t": 40, "b": 40},
    )
    return fig


def shap_waterfall_chart(
    base_value: float,
    shap_values: np.ndarray,
    display_names: list[str],
    top_n: int,
    theme_mode: str,
) -> go.Figure:
    """Native Plotly SHAP waterfall: base value -> top-N feature contributions -> prediction."""
    order = np.argsort(-np.abs(shap_values))[:top_n]
    ordered_values = shap_values[order]
    ordered_names = [display_names[i] for i in order]
    remainder = float(shap_values.sum() - ordered_values.sum())

    labels = ["Base value", *ordered_names]
    measures = ["absolute", *["relative"] * len(ordered_values)]
    y = [base_value, *ordered_values]
    if abs(remainder) > 1e-9:
        labels.append("Other features")
        measures.append("relative")
        y.append(remainder)
    labels.append("Prediction")
    measures.append("total")
    y.append(0)

    fig = go.Figure(
        go.Waterfall(
            x=labels,
            y=y,
            measure=measures,
            increasing={"marker": {"color": BRAND_COLORS["danger"]}},
            decreasing={"marker": {"color": BRAND_COLORS["success"]}},
            totals={"marker": {"color": BRAND_COLORS["primary"]}},
            connector={"line": {"color": "rgba(120,120,120,0.4)"}},
        )
    )
    fig.update_layout(
        title="SHAP Waterfall -- path from base value to P(Rejected)",
        template=plotly_template(theme_mode),
        height=320,
        margin={"t": 40, "b": 20},
        showlegend=False,
    )
    return fig


def feature_contribution_bar_chart(
    positive_features: list[dict[str, Any]],
    negative_features: list[dict[str, Any]],
    theme_mode: str,
) -> go.Figure:
    """Horizontal bar chart of top positive (green) / negative (red) contributions."""
    rows = [
        {"name": f["display_name"], "contribution": f["contribution_to_approval"]}
        for f in positive_features
    ] + [
        {"name": f["display_name"], "contribution": f["contribution_to_approval"]}
        for f in negative_features
    ]
    rows.sort(key=lambda r: r["contribution"])
    names = [r["name"] for r in rows]
    values = [r["contribution"] for r in rows]
    colors = [BRAND_COLORS["success"] if v > 0 else BRAND_COLORS["danger"] for v in values]

    fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker_color=colors))
    fig.update_layout(
        title="Feature Contributions (toward approval)",
        xaxis_title="Contribution to approval",
        template=plotly_template(theme_mode),
        height=max(240, 26 * len(names)),
        margin={"t": 40, "b": 30},
    )
    return fig


def what_if_comparison_chart(
    baseline_proba: float, modified_proba: float, theme_mode: str
) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=["Baseline", "What-If"],
            y=[baseline_proba, modified_proba],
            marker_color=[BRAND_COLORS["neutral"], BRAND_COLORS["primary"]],
            text=[f"{baseline_proba:.1%}", f"{modified_proba:.1%}"],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="P(Approved): Baseline vs. What-If",
        yaxis_title="P(Approved)",
        yaxis_range=[0, 1],
        template=plotly_template(theme_mode),
        height=260,
        margin={"t": 40, "b": 30},
    )
    return fig


def decision_distribution_chart(counts: dict[str, int], theme_mode: str) -> go.Figure:
    from loan_ai.dashboard.theme import decision_color

    labels = list(counts.keys())
    values = list(counts.values())
    colors = [decision_color(label) for label in labels]
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=colors))
    fig.update_layout(
        title="Decision Distribution",
        template=plotly_template(theme_mode),
        height=260,
        margin={"t": 40, "b": 30},
        showlegend=False,
    )
    return fig


def shap_force_html(base_value: float, shap_values: np.ndarray, features: pd.Series) -> str:
    """Self-contained HTML for SHAP's native interactive JS force plot.

    Rendered via ``st.components.v1.html`` (SHAP's own renderer, not
    reimplemented in Plotly -- it is the recognizable, standard force-plot
    visualization from the XAI literature).
    """
    import shap

    force = shap.force_plot(base_value, shap_values, features)
    return f"<head>{shap.getjs()}</head><body>{force.html()}</body>"
