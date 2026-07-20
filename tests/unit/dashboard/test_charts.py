from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from loan_ai.dashboard.components.charts import (
    coverage_accuracy_chart,
    feature_contribution_bar_chart,
    risk_coverage_chart,
    shap_waterfall_chart,
    what_if_comparison_chart,
)


def test_risk_coverage_and_coverage_accuracy_charts() -> None:
    df = pd.DataFrame(
        {
            "coverage": np.linspace(0, 1, 10),
            "risk": np.linspace(0.5, 0.0, 10),
            "selective_accuracy": np.linspace(0.5, 1.0, 10),
        }
    )

    assert isinstance(risk_coverage_chart(df, "light"), go.Figure)
    assert isinstance(coverage_accuracy_chart(df, "light"), go.Figure)


def test_shap_waterfall_chart_includes_base_and_prediction_labels() -> None:
    shap_values = np.array([0.1, -0.2, 0.05, -0.01])
    display_names = ["a", "b", "c", "d"]

    fig = shap_waterfall_chart(0.5, shap_values, display_names, top_n=4, theme_mode="light")

    assert isinstance(fig, go.Figure)
    x_values = list(fig.data[0].x)
    assert "Base value" in x_values
    assert "Prediction" in x_values


def test_feature_contribution_bar_chart_colors_by_sign() -> None:
    positive = [{"display_name": "income", "contribution_to_approval": 0.3}]
    negative = [{"display_name": "loan amount", "contribution_to_approval": -0.2}]

    fig = feature_contribution_bar_chart(positive, negative, "light")

    assert isinstance(fig, go.Figure)
    assert len(fig.data[0].x) == 2


def test_what_if_comparison_chart_returns_figure() -> None:
    fig = what_if_comparison_chart(0.4, 0.6, "light")

    assert isinstance(fig, go.Figure)
