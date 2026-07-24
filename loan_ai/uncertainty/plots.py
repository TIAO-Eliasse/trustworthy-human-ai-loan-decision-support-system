"""Publication-quality Plotly figures for Module 4 uncertainty estimation.

Pure plotting layer: every function takes plain arrays/DataFrames computed
elsewhere (``confidence.py``, ``entropy.py``, ``variance.py``,
``risk_analysis.py``, ``selective_prediction.py``) and never recomputes a
measure itself, mirroring the separation already used in
``evaluation/plots.py`` and ``calibration/plots.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from loan_ai.calibration.utils import bin_by_predicted_probability
from loan_ai.utils.logging import get_logger
from loan_ai.utils.plotting import PLOTLY_TEMPLATE, save_figure

logger = get_logger(__name__)


def bin_by_value(value: np.ndarray, correct: np.ndarray, n_bins: int) -> pd.DataFrame:
    """Bin samples by an arbitrary continuous value and compute accuracy per bin."""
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


def plot_confidence_histogram(confidence: np.ndarray, output_dir: Path) -> Path:
    """Plain histogram of confidence scores across all samples."""
    fig = go.Figure(go.Histogram(x=confidence, marker_color="#1f77b4"))
    fig.update_layout(
        title="Confidence Histogram",
        xaxis_title="Confidence score",
        yaxis_title="Count",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "confidence_histogram")


def plot_entropy_histogram(entropy: np.ndarray, output_dir: Path) -> Path:
    """Plain histogram of predictive entropy across all samples."""
    fig = go.Figure(go.Histogram(x=entropy, marker_color="#ff7f0e"))
    fig.update_layout(
        title="Entropy Histogram",
        xaxis_title="Predictive entropy",
        yaxis_title="Count",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "entropy_histogram")


def plot_prediction_variance_histogram(prediction_variance: np.ndarray, output_dir: Path) -> Path:
    """Plain histogram of per-sample tree prediction variance."""
    fig = go.Figure(go.Histogram(x=prediction_variance, marker_color="#2ca02c"))
    fig.update_layout(
        title="Prediction Variance Histogram (across trees)",
        xaxis_title="Variance of per-tree P(y=1)",
        yaxis_title="Count",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "prediction_variance_histogram")


def plot_confidence_distribution(
    confidence: np.ndarray, correct: np.ndarray, output_dir: Path
) -> Path:
    """Confidence distribution split by prediction correctness.

    A well-behaved model should show wrong predictions concentrated at
    lower confidence than correct ones.
    """
    correct = np.asarray(correct, dtype=bool)
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(x=confidence[correct], name="Correct", opacity=0.6, marker_color="#2ca02c")
    )
    fig.add_trace(
        go.Histogram(x=confidence[~correct], name="Incorrect", opacity=0.6, marker_color="#d62728")
    )
    fig.update_layout(
        title="Confidence Distribution by Correctness",
        xaxis_title="Confidence score",
        yaxis_title="Count",
        barmode="overlay",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "confidence_distribution")


def plot_uncertainty_distribution(
    uncertainty_score: np.ndarray, correct: np.ndarray, output_dir: Path
) -> Path:
    """Composite uncertainty distribution split by prediction correctness.

    The uncertainty-side counterpart to :func:`plot_confidence_distribution`
    — a well-behaved model should show wrong predictions concentrated at
    *higher* uncertainty than correct ones (the inverse pattern).
    """
    correct = np.asarray(correct, dtype=bool)
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=uncertainty_score[correct], name="Correct", opacity=0.6, marker_color="#2ca02c"
        )
    )
    fig.add_trace(
        go.Histogram(
            x=uncertainty_score[~correct], name="Incorrect", opacity=0.6, marker_color="#d62728"
        )
    )
    fig.update_layout(
        title="Uncertainty Distribution by Correctness",
        xaxis_title="Composite uncertainty score",
        yaxis_title="Count",
        barmode="overlay",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "uncertainty_distribution")


def plot_confidence_vs_accuracy(
    confidence: np.ndarray, correct: np.ndarray, output_dir: Path, n_bins: int = 10
) -> Path:
    """Binned confidence vs. empirical accuracy — expect an increasing trend."""
    stats = bin_by_value(confidence, correct, n_bins)
    fig = go.Figure(
        go.Scatter(
            x=stats["mean_value"],
            y=stats["accuracy"],
            mode="lines+markers",
            marker={"size": 8 + 12 * stats["count"] / stats["count"].max()},
        )
    )
    fig.update_layout(
        title="Confidence vs. Accuracy",
        xaxis_title="Mean confidence (bin)",
        yaxis_title="Accuracy (bin)",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "confidence_vs_accuracy")


def plot_probability_vs_accuracy(
    y_proba_positive: np.ndarray, correct: np.ndarray, output_dir: Path, n_bins: int = 10
) -> Path:
    """Binned RAW predicted probability vs. empirical accuracy.

    Unlike :func:`plot_confidence_vs_accuracy` (which folds ``P`` around
    0.5, so ``P=0.2`` and ``P=0.8`` are treated as equally "confident"),
    this keeps the probability axis unfolded -- revealing whether the
    model's difficulty is symmetric around the decision boundary or
    concentrated on one side of it. ``correct`` should be computed against
    the cost-minimizing threshold (see
    ``loan_ai.uncertainty.thresholds.find_optimal_threshold``), not the
    naive 0.5 default.
    """
    stats = bin_by_value(y_proba_positive, correct, n_bins)
    fig = go.Figure(
        go.Scatter(
            x=stats["mean_value"],
            y=stats["accuracy"],
            mode="lines+markers",
            marker={"size": 8 + 12 * stats["count"] / stats["count"].max()},
            line={"color": "#9467bd"},
        )
    )
    fig.update_layout(
        title="Predicted Probability vs. Accuracy",
        xaxis_title="Mean predicted P(Rejected) (bin)",
        yaxis_title="Accuracy (bin)",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "probability_vs_accuracy")


def plot_uncertainty_vs_accuracy(
    uncertainty_score: np.ndarray, correct: np.ndarray, output_dir: Path, n_bins: int = 10
) -> Path:
    """Binned uncertainty vs. empirical accuracy — expect a decreasing trend.

    Validates that the uncertainty measure is actually informative: higher
    uncertainty should coincide with lower accuracy.
    """
    stats = bin_by_value(uncertainty_score, correct, n_bins)
    fig = go.Figure(
        go.Scatter(
            x=stats["mean_value"],
            y=stats["accuracy"],
            mode="lines+markers",
            marker={"size": 8 + 12 * stats["count"] / stats["count"].max()},
            line={"color": "#d62728"},
        )
    )
    fig.update_layout(
        title="Uncertainty vs. Accuracy",
        xaxis_title="Mean composite uncertainty (bin)",
        yaxis_title="Accuracy (bin)",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "uncertainty_vs_accuracy")


def plot_risk_coverage_curve(risk_coverage_df: pd.DataFrame, output_dir: Path) -> Path:
    """The classic selective-prediction diagnostic: risk vs. coverage."""
    curve = risk_coverage_df.dropna(subset=["risk"]).sort_values("coverage")
    fig = go.Figure(go.Scatter(x=curve["coverage"], y=curve["risk"], mode="lines"))
    fig.update_layout(
        title="Risk-Coverage Curve",
        xaxis_title="Coverage (fraction of predictions retained)",
        yaxis_title="Risk (error rate among retained)",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "risk_coverage_curve")


def plot_coverage_accuracy_curve(selective_table: pd.DataFrame, output_dir: Path) -> Path:
    """Selective accuracy as a function of coverage."""
    curve = selective_table.dropna(subset=["selective_accuracy"]).sort_values("coverage")
    fig = go.Figure(
        go.Scatter(x=curve["coverage"], y=curve["selective_accuracy"], mode="lines")
    )
    fig.update_layout(
        title="Coverage-Accuracy Curve",
        xaxis_title="Coverage",
        yaxis_title="Selective accuracy",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "coverage_accuracy_curve")


def plot_selective_prediction_curve(selective_table: pd.DataFrame, output_dir: Path) -> Path:
    """Selective accuracy/error and coverage, as a function of the confidence threshold.

    Distinct from the coverage-indexed curves above: this is the
    operationally useful view ("if I set the cutoff at confidence=X, what
    coverage and risk do I get").
    """
    curve = selective_table.dropna(subset=["selective_accuracy"]).sort_values("threshold")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=curve["threshold"],
            y=curve["selective_accuracy"],
            mode="lines",
            name="Selective accuracy",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=curve["threshold"], y=curve["selective_error"], mode="lines", name="Selective error"
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=curve["threshold"],
            y=curve["coverage"],
            mode="lines",
            name="Coverage",
            line={"dash": "dash", "color": "gray"},
        ),
        secondary_y=True,
    )
    fig.update_layout(title="Selective Prediction Curve", template=PLOTLY_TEMPLATE)
    fig.update_xaxes(title_text="Confidence threshold")
    fig.update_yaxes(title_text="Selective accuracy / error", secondary_y=False)
    fig.update_yaxes(title_text="Coverage", secondary_y=True)
    return save_figure(fig, output_dir, "selective_prediction_curve")


def plot_confidence_calibration(
    y_true: np.ndarray, y_proba_positive: np.ndarray, output_dir: Path, n_bins: int = 10
) -> Path:
    """Verify the calibrated model is still well-calibrated on this data (Step 1).

    Same computation as Module 3's calibration curve, applied here as a
    sanity check before trusting the uncertainty measures built on top of
    these probabilities.
    """
    stats = bin_by_predicted_probability(y_true, y_proba_positive, n_bins)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "gray"}, name="Perfect"
        )
    )
    fig.add_trace(
        go.Scatter(
            x=stats["mean_predicted_prob"],
            y=stats["fraction_of_positives"],
            mode="lines+markers",
            name="Calibrated model",
        )
    )
    fig.update_layout(
        title="Confidence Calibration Plot (verification)",
        xaxis_title="Mean predicted probability",
        yaxis_title="Fraction of positives (observed)",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "confidence_calibration")


def generate_all_uncertainty_figures(
    y_true: np.ndarray,
    y_proba_positive: np.ndarray,
    confidence: np.ndarray,
    entropy: np.ndarray,
    prediction_variance: np.ndarray,
    uncertainty_score: np.ndarray,
    correct: np.ndarray,
    risk_coverage_df: pd.DataFrame,
    selective_table: pd.DataFrame,
    output_dir: Path,
    n_bins: int = 10,
    correct_at_optimal_threshold: np.ndarray | None = None,
) -> list[Path]:
    """Generate and save all Module 4 uncertainty figures (11, or 12 if
    ``correct_at_optimal_threshold`` is given).

    Args:
        correct_at_optimal_threshold: Correctness computed against the
            cost-minimizing threshold (see
            ``loan_ai.uncertainty.thresholds.find_optimal_threshold``)
            rather than the naive 0.5 default. When provided, also
            generates :func:`plot_probability_vs_accuracy`.

    Returns:
        List of paths to the saved (HTML) figure files.
    """
    paths = [
        plot_confidence_histogram(confidence, output_dir),
        plot_entropy_histogram(entropy, output_dir),
        plot_prediction_variance_histogram(prediction_variance, output_dir),
        plot_confidence_distribution(confidence, correct, output_dir),
        plot_uncertainty_distribution(uncertainty_score, correct, output_dir),
        plot_confidence_vs_accuracy(confidence, correct, output_dir, n_bins),
        plot_uncertainty_vs_accuracy(uncertainty_score, correct, output_dir, n_bins),
        plot_risk_coverage_curve(risk_coverage_df, output_dir),
        plot_coverage_accuracy_curve(selective_table, output_dir),
        plot_selective_prediction_curve(selective_table, output_dir),
        plot_confidence_calibration(y_true, y_proba_positive, output_dir, n_bins),
    ]
    if correct_at_optimal_threshold is not None:
        paths.append(
            plot_probability_vs_accuracy(
                y_proba_positive, correct_at_optimal_threshold, output_dir, n_bins
            )
        )
    logger.info("Generated %d Module 4 uncertainty figures.", len(paths))
    return paths
