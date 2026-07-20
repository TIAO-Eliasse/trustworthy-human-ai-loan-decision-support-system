"""Publication-quality figures for Module 6.

Two rendering families, deliberately kept separate:

- **Native SHAP plots** (beeswarm, summary, bar, waterfall, force,
  dependence) use SHAP's own matplotlib/JS renderers -- there is no value
  in reinventing these, they are the standard, recognizable visualizations
  in the XAI literature. Saved as static PNG (matplotlib) or interactive
  HTML (SHAP's own JS force plot).
- **Project-styled plots** (global feature importance, PDP/ICE, the
  decision plot) are built with Plotly and saved via the shared
  ``loan_ai.utils.plotting.save_figure`` helper, for consistency with every
  other module's figures (interactive HTML + static PNG).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import shap  # noqa: E402

from loan_ai.utils.logging import get_logger  # noqa: E402
from loan_ai.utils.plotting import PLOTLY_TEMPLATE, save_figure  # noqa: E402
from loan_ai.xai.local_explanations import humanize_feature_name  # noqa: E402

logger = get_logger(__name__)


def _save_matplotlib(output_dir: Path, filename: str) -> Path:
    """Save the current matplotlib figure as a PNG and close it."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{filename}.png"
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    logger.info("Saved figure: %s", path)
    return path


# ---------------------------------------------------------------------------
# Step 1: global explanation figures
# ---------------------------------------------------------------------------


def plot_global_summary(shap_values: np.ndarray, X: pd.DataFrame, output_dir: Path) -> Path:
    """SHAP Summary Plot (``shap.summary_plot``, dot/beeswarm style)."""
    shap.summary_plot(shap_values, X, show=False)
    return _save_matplotlib(output_dir, "global_summary")


def plot_beeswarm(explanation: shap.Explanation, output_dir: Path) -> Path:
    """SHAP Beeswarm Plot (modern ``shap.plots.beeswarm`` API)."""
    shap.plots.beeswarm(explanation, show=False)
    return _save_matplotlib(output_dir, "beeswarm")


def plot_shap_bar(explanation: shap.Explanation, output_dir: Path) -> Path:
    """SHAP Bar Plot: mean absolute SHAP value per feature (SHAP's own renderer)."""
    shap.plots.bar(explanation, show=False)
    return _save_matplotlib(output_dir, "shap_bar")


def plot_global_feature_importance(ranked_features: pd.DataFrame, output_dir: Path) -> Path:
    """Project-styled Plotly bar chart of the global SHAP feature ranking.

    See :func:`~loan_ai.xai.global_explanations.rank_global_feature_importance`.
    """
    display_names = [humanize_feature_name(f) for f in ranked_features["feature"]]
    fig = go.Figure(
        go.Bar(
            x=ranked_features["mean_abs_shap"][::-1],
            y=display_names[::-1],
            orientation="h",
            marker_color="#1f77b4",
        )
    )
    fig.update_layout(
        title="Global Feature Importance (mean |SHAP value|)",
        xaxis_title="Mean |SHAP value| (impact on P(Rejected))",
        template=PLOTLY_TEMPLATE,
        height=max(400, 30 * len(ranked_features)),
    )
    return save_figure(fig, output_dir, "global_feature_importance")


def plot_shap_dependence(
    feature: str, shap_values: np.ndarray, X: pd.DataFrame, output_dir: Path
) -> Path:
    """SHAP Dependence Plot for one feature.

    Uses SHAP's own renderer, which auto-picks an interaction color.
    """
    shap.dependence_plot(feature, shap_values, X, show=False)
    safe_name = feature.replace("__", "_")
    return _save_matplotlib(output_dir, f"shap_dependence_{safe_name}")


def plot_pdp_ice(pdp_ice: dict, output_dir: Path) -> Path:
    """Combined PDP + ICE plot for one feature: bold average line over thin individual curves."""
    feature = pdp_ice["feature"]
    grid = pdp_ice["grid"]
    ice = pdp_ice["ice"]
    pdp = pdp_ice["pdp"]

    fig = go.Figure()
    for row in ice:
        fig.add_trace(
            go.Scatter(
                x=grid, y=row, mode="lines", line={"color": "rgba(31,119,180,0.15)", "width": 1},
                showlegend=False, hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=grid,
            y=pdp,
            mode="lines",
            name="PDP (average)",
            line={"color": "#d62728", "width": 3},
        )
    )
    fig.update_layout(
        title=f"PDP + ICE: {humanize_feature_name(feature)}",
        xaxis_title=f"{humanize_feature_name(feature)} (processed/scaled value)",
        yaxis_title="P(Rejected)",
        template=PLOTLY_TEMPLATE,
    )
    safe_name = feature.replace("__", "_")
    return save_figure(fig, output_dir, f"pdp_ice_{safe_name}")


# ---------------------------------------------------------------------------
# Step 2: local explanation figures
# ---------------------------------------------------------------------------


def plot_waterfall(explanation_row: shap.Explanation, output_dir: Path, filename: str) -> Path:
    """SHAP Waterfall Plot for one applicant (SHAP's own renderer)."""
    shap.plots.waterfall(explanation_row, show=False)
    return _save_matplotlib(output_dir, filename)


def plot_force(
    base_value: float,
    shap_values_row: np.ndarray,
    features_row: pd.Series,
    output_dir: Path,
    filename: str,
) -> Path:
    """SHAP Force Plot for one applicant, saved as interactive HTML (SHAP's own JS renderer)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    force = shap.force_plot(base_value, shap_values_row, features_row)
    path = output_dir / f"{filename}.html"
    shap.save_html(str(path), force)
    logger.info("Saved figure: %s", path)
    return path


def plot_decision(
    base_value: float,
    shap_values: np.ndarray,
    X: pd.DataFrame,
    feature_names: list[str],
    output_dir: Path,
    labels: list[str] | None = None,
) -> Path:
    """Decision Plot: cumulative SHAP contribution path per applicant, most-important feature first.

    Built with Plotly (project convention) rather than SHAP's own matplotlib
    decision plot, so it is directly comparable across multiple applicants
    in one interactive figure -- each line is one applicant's path from the
    base value to their final predicted P(Rejected).

    Args:
        base_value: SHAP base value (expected P(Rejected)).
        shap_values: Shape ``(n_applicants, n_features)``.
        X: Processed feature matrix, same rows as ``shap_values``.
        feature_names: Feature names, in SHAP-ranked order (most important first).
        output_dir: Destination directory.
        labels: Optional per-applicant labels for the legend.

    Returns:
        Path to the saved HTML figure.
    """
    order = np.argsort(-np.abs(shap_values).mean(axis=0))
    ordered_features = [feature_names[i] for i in order]
    display_names = [humanize_feature_name(f) for f in ordered_features]

    fig = go.Figure()
    for i in range(shap_values.shape[0]):
        cumulative = base_value + np.cumsum(shap_values[i, order])
        path_x = [base_value, *cumulative]
        path_y = ["Base value", *display_names]
        label = labels[i] if labels else f"Applicant {i + 1}"
        fig.add_trace(go.Scatter(x=path_x, y=path_y, mode="lines+markers", name=label))

    fig.update_layout(
        title="Decision Plot: cumulative SHAP path to P(Rejected)",
        xaxis_title="Cumulative P(Rejected)",
        yaxis={"autorange": "reversed"},
        template=PLOTLY_TEMPLATE,
        height=max(500, 30 * len(ordered_features)),
    )
    return save_figure(fig, output_dir, "decision_plot")
