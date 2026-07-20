"""Publication-quality Plotly figures for Module 2 model evaluation.

Every figure is saved both as an interactive ``.html`` (the primary Plotly
artifact) and a static ``.png`` (via kaleido, for embedding in reports/slides).
PNG export failures are logged as warnings, not fatal — the interactive HTML
is still produced either way.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.base import clone
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    learning_curve,
)
from sklearn.model_selection import validation_curve as sk_validation_curve

from loan_ai.feature_engineering.features import compute_target_correlation
from loan_ai.utils.logging import get_logger
from loan_ai.utils.plotting import PLOTLY_TEMPLATE as _TEMPLATE
from loan_ai.utils.plotting import save_figure as _save_figure

logger = get_logger(__name__)


def plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray, output_dir: Path) -> Path:
    """Plot the ROC curve with AUC annotated in the legend."""
    y_proba_positive = y_proba[:, 1] if np.ndim(y_proba) == 2 else y_proba
    fpr, tpr, _ = roc_curve(y_true, y_proba_positive)
    auc_value = auc(fpr, tpr)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC curve (AUC = {auc_value:.3f})")
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "gray"}, name="Chance"
        )
    )
    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template=_TEMPLATE,
        legend={"x": 0.55, "y": 0.05},
    )
    return _save_figure(fig, output_dir, "roc_curve")


def plot_precision_recall_curve(y_true: np.ndarray, y_proba: np.ndarray, output_dir: Path) -> Path:
    """Plot the Precision-Recall curve with average precision annotated."""
    y_proba_positive = y_proba[:, 1] if np.ndim(y_proba) == 2 else y_proba
    precision, recall, _ = precision_recall_curve(y_true, y_proba_positive)
    ap = average_precision_score(y_true, y_proba_positive)
    baseline = float(np.mean(y_true))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=recall, y=precision, mode="lines", name=f"PR curve (AP = {ap:.3f})")
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[baseline, baseline],
            mode="lines",
            line={"dash": "dash", "color": "gray"},
            name=f"Baseline (positive rate = {baseline:.3f})",
        )
    )
    fig.update_layout(
        title="Precision-Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        template=_TEMPLATE,
    )
    return _save_figure(fig, output_dir, "precision_recall_curve")


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, output_dir: Path, labels: tuple[str, str]
) -> Path:
    """Plot an annotated confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[f"Predicted: {label}" for label in labels],
            y=[f"Actual: {label}" for label in labels],
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 16},
            showscale=True,
        )
    )
    fig.update_layout(
        title="Confusion Matrix",
        template=_TEMPLATE,
        yaxis={"autorange": "reversed"},
    )
    return _save_figure(fig, output_dir, "confusion_matrix")


def plot_feature_importance(
    model: Any, feature_names: list[str], output_dir: Path, top_n: int = 20
) -> Path:
    """Plot Random Forest feature importances as a horizontal bar chart."""
    importances = pd.Series(model.feature_importances_, index=feature_names)
    top = importances.sort_values(ascending=True).tail(top_n)

    fig = go.Figure(go.Bar(x=top.to_numpy(), y=top.index.tolist(), orientation="h"))
    fig.update_layout(
        title=f"Feature Importance (top {len(top)})",
        xaxis_title="Mean Decrease in Impurity",
        yaxis_title="Feature",
        template=_TEMPLATE,
        height=max(400, 25 * len(top)),
    )
    return _save_figure(fig, output_dir, "feature_importance")


def plot_target_correlation(
    X_train: pd.DataFrame, y_train: pd.Series, output_dir: Path, top_n: int = 20
) -> Path:
    """Plot each feature's univariate correlation with the target.

    A diagnostic companion to feature importance: a legitimate feature
    should show |correlation| well below 1.0 — a value at or near +/-1.0
    would indicate a disguised copy of the target (a data-leakage red
    flag), which this figure makes visually obvious.
    """
    correlations = compute_target_correlation(X_train, list(X_train.columns), y_train)
    top = correlations.reindex(correlations.abs().sort_values().index).tail(top_n)
    colors = ["crimson" if v < 0 else "steelblue" for v in top.to_numpy()]

    fig = go.Figure(
        go.Bar(x=top.to_numpy(), y=top.index.tolist(), orientation="h", marker_color=colors)
    )
    fig.add_vline(x=0, line_color="gray")
    fig.update_layout(
        title=f"Feature Correlation with Target (top {len(top)})",
        xaxis_title="Pearson correlation with loan_status (encoded)",
        xaxis_range=[-1, 1],
        yaxis_title="Feature",
        template=_TEMPLATE,
        height=max(400, 25 * len(top)),
    )
    return _save_figure(fig, output_dir, "target_correlation")


def plot_learning_curve(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    scoring: str,
    seed: int,
    output_dir: Path,
    cv_folds: int = 5,
) -> Path:
    """Plot training vs. validation score as a function of training set size.

    Diagnoses over/underfitting: a persistent large gap between the two
    curves signals overfitting (more data or more regularization would
    help); both curves plateauing at a low score signals underfitting.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    train_sizes, train_scores, val_scores = learning_curve(
        clone(estimator),
        X,
        y,
        cv=cv,
        scoring=scoring,
        train_sizes=np.linspace(0.1, 1.0, 8),
        n_jobs=-1,
    )

    fig = go.Figure()
    for scores, name, color in (
        (train_scores, "Training score", "rgb(31, 119, 180)"),
        (val_scores, "Validation score", "rgb(255, 127, 14)"),
    ):
        mean = scores.mean(axis=1)
        std = scores.std(axis=1)
        fig.add_trace(
            go.Scatter(
                x=train_sizes, y=mean, mode="lines+markers", name=name, line={"color": color}
            )
        )
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([train_sizes, train_sizes[::-1]]),
                y=np.concatenate([mean + std, (mean - std)[::-1]]),
                fill="toself",
                fillcolor=color.replace("rgb", "rgba").replace(")", ", 0.15)"),
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        title=f"Learning Curve ({scoring})",
        xaxis_title="Training set size",
        yaxis_title=scoring,
        template=_TEMPLATE,
    )
    return _save_figure(fig, output_dir, "learning_curve")


def plot_validation_curve(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    param_name: str,
    param_range: list[Any],
    scoring: str,
    seed: int,
    output_dir: Path,
    cv_folds: int = 5,
) -> Path:
    """Plot training vs. validation score as a function of one hyperparameter.

    All other hyperparameters are held fixed at the values already set on
    ``estimator`` (typically the tuned best model) — only ``param_name`` varies.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    train_scores, val_scores = sk_validation_curve(
        clone(estimator),
        X,
        y,
        param_name=param_name,
        param_range=param_range,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    x_values = [str(v) for v in param_range]
    fig = go.Figure()
    for scores, name, color in (
        (train_scores, "Training score", "rgb(31, 119, 180)"),
        (val_scores, "Validation score", "rgb(255, 127, 14)"),
    ):
        mean = scores.mean(axis=1)
        std = scores.std(axis=1)
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=mean,
                mode="lines+markers",
                name=name,
                line={"color": color},
                error_y={"type": "data", "array": std, "visible": True},
            )
        )

    fig.update_layout(
        title=f"Validation Curve — {param_name} ({scoring})",
        xaxis_title=param_name,
        yaxis_title=scoring,
        template=_TEMPLATE,
    )
    return _save_figure(fig, output_dir, "validation_curve")


def plot_hyperparameter_search_results(
    randomized_search: RandomizedSearchCV, output_dir: Path
) -> Path:
    """Plot a parallel-coordinates overview of the RandomizedSearchCV results.

    Each line is one sampled hyperparameter combination; color encodes the
    mean CV score, making it easy to see which parameter regions the search
    favored.
    """
    results = pd.DataFrame(randomized_search.cv_results_)

    def _encode(series: pd.Series) -> tuple[np.ndarray, list[Any], list[str]]:
        # Built on plain str()/None checks rather than Series.astype(str):
        # pandas' Arrow-backed string conversion turns a Python None mixed
        # with floats/strings into float NaN instead of the string "None",
        # which then breaks sorting a list of mixed str/float categories.
        str_values = ["None" if v is None else str(v) for v in series]
        categories = sorted(set(str_values))
        codes = np.array([categories.index(v) for v in str_values])
        return codes, list(range(len(categories))), categories

    max_depth_codes, max_depth_tickvals, max_depth_ticktext = _encode(results["param_max_depth"])
    max_features_codes, mf_tickvals, mf_ticktext = _encode(results["param_max_features"])
    bootstrap_codes, bs_tickvals, bs_ticktext = _encode(results["param_bootstrap"])
    class_weight_codes, cw_tickvals, cw_ticktext = _encode(results["param_class_weight"])

    dimensions = [
        {"label": "n_estimators", "values": results["param_n_estimators"].astype(float)},
        {
            "label": "max_depth",
            "values": max_depth_codes,
            "tickvals": max_depth_tickvals,
            "ticktext": max_depth_ticktext,
        },
        {"label": "min_samples_split", "values": results["param_min_samples_split"].astype(float)},
        {"label": "min_samples_leaf", "values": results["param_min_samples_leaf"].astype(float)},
        {
            "label": "max_features",
            "values": max_features_codes,
            "tickvals": mf_tickvals,
            "ticktext": mf_ticktext,
        },
        {
            "label": "bootstrap",
            "values": bootstrap_codes,
            "tickvals": bs_tickvals,
            "ticktext": bs_ticktext,
        },
        {
            "label": "class_weight",
            "values": class_weight_codes,
            "tickvals": cw_tickvals,
            "ticktext": cw_ticktext,
        },
        {"label": "mean_test_score", "values": results["mean_test_score"]},
    ]

    fig = go.Figure(
        data=go.Parcoords(
            line={
                "color": results["mean_test_score"],
                "colorscale": "Viridis",
                "showscale": True,
                "colorbar": {"title": "CV score"},
            },
            dimensions=dimensions,
        )
    )
    fig.update_layout(
        title="Hyperparameter Optimization Results (RandomizedSearchCV)", template=_TEMPLATE
    )
    return _save_figure(fig, output_dir, "hyperparameter_optimization_results")


def plot_cv_score_distribution(
    cv_summary: dict[str, dict[str, Any]],
    output_dir: Path,
    metrics: tuple[str, ...] = (
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc",
        "mcc",
    ),
) -> Path:
    """Plot the per-fold score distribution from repeated CV, as small-multiple box plots.

    Each metric gets its own panel (scales differ, e.g. MCC in [-1, 1] vs.
    accuracy in [0, 1]), showing the spread across all 50 CV folds — a
    direct, visual counterpart to the mean/std/CI numbers in the CV summary.
    """
    fig = make_subplots(rows=1, cols=len(metrics), subplot_titles=metrics)
    for i, metric in enumerate(metrics, start=1):
        values = cv_summary[metric]["values"]
        fig.add_trace(
            go.Box(y=values, name=metric, boxmean="sd", showlegend=False),
            row=1,
            col=i,
        )
    fig.update_layout(
        title="Cross-Validation Score Distribution (10-fold x 5-repeat)",
        template=_TEMPLATE,
        height=500,
        width=max(1200, 150 * len(metrics)),
    )
    return _save_figure(fig, output_dir, "cv_score_distribution")


def generate_all_evaluation_figures(
    best_model: Any,
    grid_search: GridSearchCV,
    randomized_search: RandomizedSearchCV,
    cv_summary: dict[str, dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list[str],
    scoring: str,
    seed: int,
    output_dir: Path,
    target_labels: tuple[str, str] = ("Approved", "Rejected"),
) -> list[Path]:
    """Generate and save every Module 2 evaluation figure.

    ROC/PR curves and the confusion matrix are computed on the held-out
    test set (the only point where test set predictions are used); the
    learning curve, validation curve, and hyperparameter search plots use
    the training set, consistent with how those diagnostics are meant to be
    read (data efficiency and search behavior, not final performance).

    Returns:
        List of paths to the saved (HTML) figure files.
    """
    y_test_pred = best_model.predict(X_test)
    y_test_proba = best_model.predict_proba(X_test)

    paths = [
        plot_roc_curve(y_test, y_test_proba, output_dir),
        plot_precision_recall_curve(y_test, y_test_proba, output_dir),
        plot_confusion_matrix(y_test, y_test_pred, output_dir, target_labels),
        plot_feature_importance(best_model, feature_names, output_dir),
        plot_target_correlation(X_train, y_train, output_dir),
        plot_learning_curve(best_model, X_train, y_train, scoring, seed, output_dir),
        plot_validation_curve(
            best_model,
            X_train,
            y_train,
            param_name="n_estimators",
            param_range=[50, 100, 200, 300, 400, 500, 600, 800],
            scoring=scoring,
            seed=seed,
            output_dir=output_dir,
        ),
        plot_hyperparameter_search_results(randomized_search, output_dir),
        plot_cv_score_distribution(cv_summary, output_dir),
    ]
    logger.info("Generated %d Module 2 evaluation figures.", len(paths))
    return paths
