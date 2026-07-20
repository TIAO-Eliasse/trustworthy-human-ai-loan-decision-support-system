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
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from loan_ai.calibration.utils import bin_by_predicted_probability
from loan_ai.dashboard.theme import BRAND_COLORS, plotly_template


def roc_curve_chart(y_true: np.ndarray, y_proba: np.ndarray, theme_mode: str) -> go.Figure:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = float(np.trapezoid(tpr, fpr))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC={auc:.3f})", line={"width": 3})
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Chance", line={"dash": "dash", "color": "gray"}
        )
    )
    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template=plotly_template(theme_mode),
        height=380,
    )
    return fig


def pr_curve_chart(y_true: np.ndarray, y_proba: np.ndarray, theme_mode: str) -> go.Figure:
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    fig = go.Figure(go.Scatter(x=recall, y=precision, mode="lines", line={"width": 3}))
    fig.update_layout(
        title="Precision-Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        template=plotly_template(theme_mode),
        height=380,
    )
    return fig


def confusion_matrix_chart(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    theme_mode: str,
    labels: tuple[str, str] = ("Approved", "Rejected"),
) -> go.Figure:
    matrix = confusion_matrix(y_true, y_pred)
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=[f"Predicted: {label}" for label in labels],
            y=[f"Actual: {label}" for label in labels],
            colorscale="Blues",
            text=matrix,
            texttemplate="%{text}",
            showscale=False,
        )
    )
    fig.update_layout(title="Confusion Matrix", template=plotly_template(theme_mode), height=380)
    fig.update_yaxes(autorange="reversed")
    return fig


def calibration_curve_chart(
    y_true: np.ndarray, y_proba: np.ndarray, theme_mode: str, n_bins: int = 10
) -> go.Figure:
    stats = bin_by_predicted_probability(np.asarray(y_true), np.asarray(y_proba), n_bins)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line={"dash": "dash", "color": "gray"}
        )
    )
    fig.add_trace(
        go.Scatter(
            x=stats["mean_predicted_prob"],
            y=stats["fraction_of_positives"],
            mode="lines+markers",
            name="Model",
            marker={"size": 8},
        )
    )
    fig.update_layout(
        title="Calibration Curve (Reliability Diagram)",
        xaxis_title="Mean predicted probability",
        yaxis_title="Fraction of positives (observed)",
        template=plotly_template(theme_mode),
        height=380,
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
        height=360,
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
        height=360,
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
        height=340,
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
        height=340,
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
        height=440,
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
        height=max(320, 32 * len(names)),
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
        height=340,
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
        height=340,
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


def cv_score_distribution_chart(values: list[float], theme_mode: str) -> go.Figure:
    fig = go.Figure(
        go.Box(y=values, name="CV ROC-AUC", marker_color=BRAND_COLORS["primary"], boxmean="sd")
    )
    fig.update_layout(
        title="Repeated Cross-Validation Score Distribution",
        yaxis_title="ROC-AUC",
        template=plotly_template(theme_mode),
        height=380,
    )
    return fig
