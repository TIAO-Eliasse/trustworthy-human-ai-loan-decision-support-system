"""Publication-quality Plotly figures for Module 3 probability calibration.

Every figure accepts the same ``predictions`` shape: a dict keyed by model
name (e.g. ``"Original (uncalibrated)"``, ``"Platt Scaling (Sigmoid)"``,
``"Isotonic Regression"``), each value a dict with ``"y_pred"`` and
``"y_proba_positive"`` arrays — so adding a fourth model (e.g. a future
temperature-scaling calibrator) needs no changes to any plotting function.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from loan_ai.calibration.utils import bin_by_confidence, bin_by_predicted_probability, compute_ece
from loan_ai.utils.logging import get_logger
from loan_ai.utils.plotting import PLOTLY_TEMPLATE, save_figure

logger = get_logger(__name__)

_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

ModelPredictions = dict[str, dict[str, np.ndarray]]


def _color_for(index: int) -> str:
    return _COLORS[index % len(_COLORS)]


def _diagonal_trace(name: str, x_range: tuple[float, float] = (0, 1)) -> go.Scatter:
    """A dashed y=x reference line, shared across several calibration figures."""
    return go.Scatter(
        x=list(x_range),
        y=list(x_range),
        mode="lines",
        line={"dash": "dash", "color": "gray"},
        name=name,
    )


def plot_calibration_curve(
    y_true: np.ndarray, predictions: ModelPredictions, output_dir: Path, n_bins: int = 10
) -> Path:
    """Plot the classic calibration curve: mean predicted P(y=1) vs. observed frequency.

    A perfectly calibrated model's line sits on the diagonal. This overlays
    every model on one chart for direct visual comparison.
    """
    fig = go.Figure()
    fig.add_trace(_diagonal_trace("Perfectly calibrated"))
    for i, (name, preds) in enumerate(predictions.items()):
        stats = bin_by_predicted_probability(y_true, preds["y_proba_positive"], n_bins)
        fig.add_trace(
            go.Scatter(
                x=stats["mean_predicted_prob"],
                y=stats["fraction_of_positives"],
                mode="lines+markers",
                name=name,
                line={"color": _color_for(i)},
            )
        )
    fig.update_layout(
        title="Calibration Curve",
        xaxis_title="Mean predicted probability",
        yaxis_title="Fraction of positives (observed)",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "calibration_curve")


def plot_reliability_diagram(
    y_true: np.ndarray, predictions: ModelPredictions, output_dir: Path, n_bins: int = 10
) -> Path:
    """Plot a per-model reliability diagram (Guo et al. 2017 style).

    One panel per model: bars show accuracy per confidence bin, a marker
    shows the mean confidence in that bin — the visual gap between bar and
    marker is exactly what Expected Calibration Error quantifies.
    """
    names = list(predictions.keys())
    fig = make_subplots(rows=1, cols=len(names), subplot_titles=names, shared_yaxes=True)

    for i, name in enumerate(names, start=1):
        preds = predictions[name]
        stats = bin_by_confidence(y_true, preds["y_pred"], preds["y_proba_positive"], n_bins)
        bin_centers = (stats["bin_lower"] + stats["bin_upper"]) / 2
        fig.add_trace(
            go.Bar(
                x=bin_centers,
                y=stats["accuracy"],
                name=f"{name} accuracy",
                marker_color=_color_for(i - 1),
                showlegend=False,
            ),
            row=1,
            col=i,
        )
        fig.add_trace(
            go.Scatter(
                x=bin_centers,
                y=stats["mean_confidence"],
                mode="markers",
                marker={"color": "black", "symbol": "diamond", "size": 8},
                name="Mean confidence",
                showlegend=(i == 1),
            ),
            row=1,
            col=i,
        )
        fig.add_trace(
            go.Scatter(
                x=[0.5, 1],
                y=[0.5, 1],
                mode="lines",
                line={"dash": "dash", "color": "gray"},
                showlegend=False,
            ),
            row=1,
            col=i,
        )

    fig.update_layout(
        title="Reliability Diagram (accuracy per confidence bin, vs. mean confidence)",
        template=PLOTLY_TEMPLATE,
        height=450,
    )
    fig.update_xaxes(title_text="Confidence bin")
    fig.update_yaxes(title_text="Accuracy", col=1)
    return save_figure(fig, output_dir, "reliability_diagram")


def plot_confidence_histogram(
    y_true: np.ndarray, predictions: ModelPredictions, output_dir: Path, n_bins: int = 10
) -> Path:
    """Plot the distribution of prediction confidence (max(p, 1-p)) per model."""
    fig = go.Figure()
    for i, (name, preds) in enumerate(predictions.items()):
        confidence = np.maximum(preds["y_proba_positive"], 1 - preds["y_proba_positive"])
        fig.add_trace(
            go.Histogram(
                x=confidence,
                name=name,
                opacity=0.6,
                marker_color=_color_for(i),
                xbins={"start": 0.5, "end": 1.0, "size": 0.5 / n_bins},
            )
        )
    fig.update_layout(
        title="Confidence Histogram",
        xaxis_title="Confidence in predicted class",
        yaxis_title="Count",
        barmode="overlay",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "confidence_histogram")


def plot_probability_distribution(
    y_true: np.ndarray, predictions: ModelPredictions, output_dir: Path
) -> Path:
    """Plot the predicted P(y=1) distribution, split by true class, per model.

    Shows separation quality (how cleanly the two class distributions are
    pulled apart) independent of confidence/accuracy framing.
    """
    names = list(predictions.keys())
    fig = make_subplots(rows=1, cols=len(names), subplot_titles=names, shared_yaxes=True)

    for i, name in enumerate(names, start=1):
        proba = predictions[name]["y_proba_positive"]
        class_labels = ((0, "Actual: Approved", "#1f77b4"), (1, "Actual: Rejected", "#d62728"))
        for cls, label, color in class_labels:
            mask = y_true == cls
            fig.add_trace(
                go.Histogram(
                    x=proba[mask],
                    name=label,
                    opacity=0.6,
                    marker_color=color,
                    showlegend=(i == 1),
                    xbins={"start": 0, "end": 1, "size": 0.05},
                ),
                row=1,
                col=i,
            )

    fig.update_layout(
        title="Predicted Probability Distribution by True Class",
        barmode="overlay",
        template=PLOTLY_TEMPLATE,
        height=450,
    )
    fig.update_xaxes(title_text="Predicted P(loan_status = Rejected)")
    fig.update_yaxes(title_text="Count", col=1)
    return save_figure(fig, output_dir, "probability_distribution")


def plot_calibration_error(
    y_true: np.ndarray, predictions: ModelPredictions, output_dir: Path, n_bins: int = 10
) -> Path:
    """Plot the per-bin |accuracy - confidence| gap, grouped by model.

    Directly visualizes where each model's ECE/MCE come from — which
    confidence regions are over- or under-confident.
    """
    fig = go.Figure()
    for i, (name, preds) in enumerate(predictions.items()):
        stats = bin_by_confidence(y_true, preds["y_pred"], preds["y_proba_positive"], n_bins)
        bin_centers = (stats["bin_lower"] + stats["bin_upper"]) / 2
        fig.add_trace(
            go.Bar(x=bin_centers, y=stats["gap"].abs(), name=name, marker_color=_color_for(i))
        )
    fig.update_layout(
        title="Calibration Error per Confidence Bin",
        xaxis_title="Confidence bin",
        yaxis_title="|Accuracy - Confidence|",
        barmode="group",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "calibration_error")


def plot_confidence_vs_accuracy(
    y_true: np.ndarray, predictions: ModelPredictions, output_dir: Path, n_bins: int = 10
) -> Path:
    """Scatter mean confidence vs. accuracy per bin, all models on one chart.

    A compact "at a glance" comparison: points on the diagonal are
    well-calibrated bins; points below the diagonal are over-confident,
    above are under-confident.
    """
    fig = go.Figure()
    fig.add_trace(_diagonal_trace("Perfect", (0.5, 1)))
    for i, (name, preds) in enumerate(predictions.items()):
        stats = bin_by_confidence(y_true, preds["y_pred"], preds["y_proba_positive"], n_bins)
        fig.add_trace(
            go.Scatter(
                x=stats["mean_confidence"],
                y=stats["accuracy"],
                mode="markers",
                name=name,
                marker={
                    "color": _color_for(i),
                    "size": 10 + stats["count"] / stats["count"].max() * 10,
                },
            )
        )
    fig.update_layout(
        title="Confidence vs. Accuracy (per bin)",
        xaxis_title="Mean confidence",
        yaxis_title="Accuracy",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "confidence_vs_accuracy")


def plot_before_after_calibration(
    y_true: np.ndarray,
    original_proba: np.ndarray,
    calibrated_proba: np.ndarray,
    original_name: str,
    calibrated_name: str,
    output_dir: Path,
    n_bins: int = 10,
) -> Path:
    """Plot a focused before/after calibration curve comparison.

    Restricted to exactly two series (original vs. the selected best
    calibrated model), with each one's ECE annotated, for a report-ready
    "did calibration help" figure distinct from the full multi-model
    ``plot_calibration_curve``.
    """
    fig = go.Figure()
    fig.add_trace(_diagonal_trace("Perfectly calibrated"))
    for proba, name, color in (
        (original_proba, original_name, _COLORS[0]),
        (calibrated_proba, calibrated_name, _COLORS[2]),
    ):
        stats = bin_by_predicted_probability(y_true, proba, n_bins)
        y_pred = (proba >= 0.5).astype(int)
        ece = compute_ece(y_true, y_pred, proba, n_bins)
        fig.add_trace(
            go.Scatter(
                x=stats["mean_predicted_prob"],
                y=stats["fraction_of_positives"],
                mode="lines+markers",
                name=f"{name} (ECE={ece:.4f})",
                line={"color": color},
            )
        )
    fig.update_layout(
        title="Before vs. After Calibration",
        xaxis_title="Mean predicted probability",
        yaxis_title="Fraction of positives (observed)",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "before_after_calibration")


def generate_all_calibration_figures(
    y_true: np.ndarray,
    predictions: ModelPredictions,
    original_name: str,
    best_name: str,
    output_dir: Path,
    n_bins: int = 10,
) -> list[Path]:
    """Generate and save all 7 Module 3 calibration figures.

    Args:
        y_true: Ground-truth binary labels (0/1), on the held-out test set.
        predictions: Dict keyed by model name, each with ``y_pred`` and
            ``y_proba_positive`` arrays (same length as ``y_true``).
        original_name: Key in ``predictions`` for the uncalibrated model.
        best_name: Key in ``predictions`` for the selected best calibrated model.
        output_dir: Directory to save figures into.
        n_bins: Number of bins for all binned diagnostics.

    Returns:
        List of paths to the saved (HTML) figure files.
    """
    paths = [
        plot_calibration_curve(y_true, predictions, output_dir, n_bins),
        plot_reliability_diagram(y_true, predictions, output_dir, n_bins),
        plot_confidence_histogram(y_true, predictions, output_dir, n_bins),
        plot_probability_distribution(y_true, predictions, output_dir),
        plot_calibration_error(y_true, predictions, output_dir, n_bins),
        plot_confidence_vs_accuracy(y_true, predictions, output_dir, n_bins),
        plot_before_after_calibration(
            y_true,
            predictions[original_name]["y_proba_positive"],
            predictions[best_name]["y_proba_positive"],
            original_name,
            best_name,
            output_dir,
            n_bins,
        ),
    ]
    logger.info("Generated %d Module 3 calibration figures.", len(paths))
    return paths
