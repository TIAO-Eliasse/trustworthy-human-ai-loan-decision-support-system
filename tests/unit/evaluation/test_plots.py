from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from loan_ai.evaluation.metrics import repeated_stratified_cv
from loan_ai.evaluation.plots import (
    plot_confusion_matrix,
    plot_cv_score_distribution,
    plot_feature_importance,
    plot_hyperparameter_search_results,
    plot_precision_recall_curve,
    plot_roc_curve,
    plot_target_correlation,
)


def test_plot_roc_curve_creates_html(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_proba = np.array([[0.9, 0.1], [0.6, 0.4], [0.3, 0.7], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])

    path = plot_roc_curve(y_true, y_proba, tmp_path)

    assert path.exists()
    assert path.suffix == ".html"
    assert path.stat().st_size > 0


def test_plot_precision_recall_curve_creates_html(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_proba = np.array([[0.9, 0.1], [0.6, 0.4], [0.3, 0.7], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])

    path = plot_precision_recall_curve(y_true, y_proba, tmp_path)

    assert path.exists()


def test_plot_confusion_matrix_creates_html(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])

    path = plot_confusion_matrix(y_true, y_pred, tmp_path, labels=("Approved", "Rejected"))

    assert path.exists()


def test_plot_feature_importance_creates_html(tmp_path: Path) -> None:
    X, y = make_classification(n_samples=100, n_features=5, random_state=0)
    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)
    feature_names = [f"feature_{i}" for i in range(5)]

    path = plot_feature_importance(model, feature_names, tmp_path)

    assert path.exists()


def test_plot_target_correlation_creates_html(tmp_path: Path) -> None:
    rng = np.random.RandomState(0)
    y_train = pd.Series(rng.randint(0, 2, size=100))
    X_train = pd.DataFrame(
        {
            "predictive": y_train * 5 + rng.normal(size=100),
            "noise": rng.normal(size=100),
        }
    )

    path = plot_target_correlation(X_train, y_train, tmp_path)

    assert path.exists()


def test_plot_hyperparameter_search_results_handles_none_valued_params(tmp_path: Path) -> None:
    # Regression test: param_max_features/param_max_depth mixing None with
    # floats/strings previously crashed _encode() (pandas converts a bare
    # None to float NaN via astype(str), breaking sorted() on mixed types).
    from scipy.stats import randint
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import RandomizedSearchCV

    X, y = make_classification(n_samples=100, n_features=6, random_state=0)
    search = RandomizedSearchCV(
        RandomForestClassifier(random_state=0),
        param_distributions={
            "n_estimators": randint(10, 30),
            "max_depth": [None, 5, 10],
            "max_features": ["sqrt", "log2", 0.5, None],
            "min_samples_split": randint(2, 5),
            "min_samples_leaf": randint(1, 3),
            "bootstrap": [True, False],
            "class_weight": [None, "balanced"],
        },
        n_iter=6,
        cv=3,
        random_state=0,
    )
    search.fit(X, y)

    path = plot_hyperparameter_search_results(search, tmp_path)

    assert path.exists()


def test_plot_cv_score_distribution_creates_html(tmp_path: Path) -> None:
    X, y = make_classification(n_samples=100, n_features=5, weights=[0.6, 0.4], random_state=0)
    model = RandomForestClassifier(n_estimators=10, random_state=0)
    cv_summary = repeated_stratified_cv(model, X, y, n_splits=3, n_repeats=1, seed=0)

    path = plot_cv_score_distribution(cv_summary, tmp_path)

    assert path.exists()
