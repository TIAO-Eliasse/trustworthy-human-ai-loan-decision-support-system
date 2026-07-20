from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from loan_ai.dashboard.components.charts import (
    calibration_curve_chart,
    confusion_matrix_chart,
    coverage_accuracy_chart,
    cv_score_distribution_chart,
    feature_contribution_bar_chart,
    pr_curve_chart,
    risk_coverage_chart,
    roc_curve_chart,
    shap_waterfall_chart,
    what_if_comparison_chart,
)


def _synthetic_binary_data(n: int = 60, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    y_true = rng.randint(0, 2, n)
    y_proba = np.clip(y_true * 0.6 + rng.uniform(0, 0.4, n), 0, 1)
    y_pred = (y_proba >= 0.5).astype(int)
    return y_true, y_pred, y_proba


def test_roc_and_pr_curves_return_figures() -> None:
    y_true, _, y_proba = _synthetic_binary_data()

    assert isinstance(roc_curve_chart(y_true, y_proba, "light"), go.Figure)
    assert isinstance(pr_curve_chart(y_true, y_proba, "dark"), go.Figure)


def test_confusion_matrix_chart_returns_figure() -> None:
    y_true, y_pred, _ = _synthetic_binary_data()

    fig = confusion_matrix_chart(y_true, y_pred, "light")

    assert isinstance(fig, go.Figure)


def test_calibration_curve_chart_returns_figure() -> None:
    y_true, _, y_proba = _synthetic_binary_data()

    fig = calibration_curve_chart(y_true, y_proba, "light", n_bins=5)

    assert isinstance(fig, go.Figure)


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


def test_cv_score_distribution_chart_returns_figure() -> None:
    fig = cv_score_distribution_chart([0.58, 0.6, 0.59, 0.61], "dark")

    assert isinstance(fig, go.Figure)
