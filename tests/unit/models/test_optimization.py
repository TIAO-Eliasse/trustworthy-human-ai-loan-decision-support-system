from __future__ import annotations

from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from loan_ai.models.optimization import (
    build_grid_around_best,
    get_param_distributions,
    run_grid_search,
    run_randomized_search,
)
from loan_ai.utils.config import GridSearchConfig, RandomizedSearchConfig


def test_get_param_distributions_has_all_required_hyperparameters() -> None:
    distributions = get_param_distributions()

    assert set(distributions.keys()) == {
        "n_estimators",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "max_features",
        "bootstrap",
        "class_weight",
    }
    assert distributions["class_weight"] == [None, "balanced", "balanced_subsample"]


def test_get_param_distributions_respects_class_weight_options_override() -> None:
    distributions = get_param_distributions(class_weight_options=["balanced"])

    assert distributions["class_weight"] == ["balanced"]


def test_build_grid_around_best_numeric_max_depth() -> None:
    best_params = {
        "n_estimators": 300,
        "max_depth": 10,
        "min_samples_split": 4,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "bootstrap": True,
        "class_weight": "balanced",
    }
    config = GridSearchConfig(
        cv_folds=5,
        n_estimators_span=100,
        max_depth_span=5,
        min_samples_split_span=2,
        min_samples_leaf_span=2,
    )

    grid = build_grid_around_best(best_params, config)

    assert grid["n_estimators"] == [200, 300, 400]
    assert grid["max_depth"] == [5, 10, 15]
    assert grid["max_features"] == ["sqrt"]
    assert grid["bootstrap"] == [True]
    assert grid["class_weight"] == ["balanced"]


def test_build_grid_around_best_none_max_depth() -> None:
    best_params = {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": None,
        "bootstrap": False,
        "class_weight": None,
    }
    config = GridSearchConfig(
        cv_folds=5,
        n_estimators_span=100,
        max_depth_span=5,
        min_samples_split_span=2,
        min_samples_leaf_span=2,
    )

    grid = build_grid_around_best(best_params, config)

    assert None in grid["max_depth"]


def test_run_randomized_search_returns_fitted_search() -> None:
    X, y = make_classification(n_samples=150, n_features=8, weights=[0.6, 0.4], random_state=0)
    config = RandomizedSearchConfig(n_iter=3, cv_folds=3)

    search = run_randomized_search(X, y, seed=0, config=config, scoring="roc_auc")

    assert isinstance(search, RandomizedSearchCV)
    assert search.best_params_ is not None
    assert hasattr(search.best_estimator_, "predict_proba")


def test_run_randomized_search_with_repeated_cv_and_fixed_class_weight() -> None:
    X, y = make_classification(n_samples=150, n_features=8, weights=[0.6, 0.4], random_state=0)
    config = RandomizedSearchConfig(
        n_iter=3, cv_folds=3, cv_repeats=2, class_weight_options=["balanced"]
    )

    search = run_randomized_search(X, y, seed=0, config=config, scoring="roc_auc")

    assert search.best_params_["class_weight"] == "balanced"
    # 3 folds x 2 repeats = 6 splits actually run per candidate.
    split_keys = [
        k for k in search.cv_results_ if k.startswith("split") and k.endswith("_test_score")
    ]
    assert len(split_keys) == 6


def test_run_grid_search_returns_fitted_search() -> None:
    X, y = make_classification(n_samples=150, n_features=8, weights=[0.6, 0.4], random_state=0)
    param_grid = {
        "n_estimators": [20, 30],
        "max_depth": [None, 5],
        "min_samples_split": [2],
        "min_samples_leaf": [1],
        "max_features": ["sqrt"],
        "bootstrap": [True],
        "class_weight": ["balanced"],
    }
    config = GridSearchConfig(
        cv_folds=3,
        n_estimators_span=10,
        max_depth_span=2,
        min_samples_split_span=1,
        min_samples_leaf_span=1,
    )

    search = run_grid_search(X, y, seed=0, param_grid=param_grid, config=config, scoring="roc_auc")

    assert isinstance(search, GridSearchCV)
    assert search.best_params_["n_estimators"] in {20, 30}
