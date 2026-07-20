"""Two-phase hyperparameter optimization for the Random Forest model.

Phase 1 (:func:`run_randomized_search`) explores a wide 7-dimensional space
cheaply via random sampling. Phase 2 (:func:`run_grid_search`) exhaustively
searches a small grid built around the winning region from phase 1. This is
far more compute-efficient than a single exhaustive grid over the full
space, while still getting exhaustive coverage where it matters.
"""

from __future__ import annotations

from typing import Any

from scipy.stats import randint
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, RepeatedStratifiedKFold

from loan_ai.models.random_forest import build_random_forest
from loan_ai.utils.config import GridSearchConfig, RandomizedSearchConfig
from loan_ai.utils.exceptions import ModelTrainingError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


def get_param_distributions(class_weight_options: list[Any] | None = None) -> dict[str, Any]:
    """Define the Phase 1 (RandomizedSearchCV) search space.

    Rationale for each hyperparameter:
      - ``n_estimators`` (100-800): number of trees. More trees reduce the
        variance of the ensemble's averaged prediction, with diminishing
        returns past a point specific to the dataset; searching a wide
        range lets CV find where that plateau is instead of guessing.
      - ``max_depth`` (None or 5-30): controls individual tree complexity.
        Unconstrained trees (``None``) risk overfitting on a modest
        ~2988-row training set even with bagging; shallower trees trade
        bias for variance reduction and less tree-to-tree correlation.
      - ``min_samples_split`` (2-20): minimum samples required to split a
        node. Higher values regularize by refusing to split on small,
        potentially noisy subsets.
      - ``min_samples_leaf`` (1-10): minimum samples per leaf. Higher values
        smooth the decision boundary, reducing sensitivity to individual
        noisy points — relevant given the known asset-value data anomaly
        from Module 1.
      - ``max_features``: number of features considered at each split. This
        is the primary mechanism that decorrelates trees in the ensemble
        (bagging's variance-reduction benefit depends on it); too high
        (``None``, using all features) makes trees behave more like a
        single deep tree, too low increases each tree's individual bias.
      - ``bootstrap`` (True/False): whether trees train on bootstrap
        resamples (standard Random Forest) or the full dataset each time.
        Searched because disabling it can help on smaller datasets, where
        losing ~37% of rows per tree to out-of-bag sampling matters more.
      - ``class_weight``: reweights classes inversely to frequency, to
        counteract the ~62/38 Approved/Rejected imbalance found in Module 1.
        ``balanced_subsample`` recomputes weights per bootstrap sample
        rather than globally, which can behave differently precisely
        because of bootstrap sampling variance.

    Args:
        class_weight_options: Values to search for ``class_weight``. Defaults
            to ``[None, "balanced", "balanced_subsample"]``. Pass a
            single-element list (e.g. ``["balanced"]``) to hold class
            balancing fixed across the search — useful when the signal is
            weak enough that CV would otherwise trade balancing away for a
            noise-level metric gain at a real cost to minority-class recall.

    Returns:
        A dict mapping hyperparameter names to scipy distributions or lists,
        as expected by ``RandomizedSearchCV(param_distributions=...)``.
    """
    return {
        "n_estimators": randint(100, 801),
        "max_depth": [None, 5, 10, 15, 20, 25, 30],
        "min_samples_split": randint(2, 21),
        "min_samples_leaf": randint(1, 11),
        "max_features": ["sqrt", "log2", 0.3, 0.5, 0.7, None],
        "bootstrap": [True, False],
        "class_weight": class_weight_options or [None, "balanced", "balanced_subsample"],
    }


def run_randomized_search(
    X: Any,
    y: Any,
    seed: int,
    config: RandomizedSearchConfig,
    scoring: str,
) -> RandomizedSearchCV:
    """Run Phase 1: RandomizedSearchCV over the full hyperparameter space.

    Args:
        X: Training feature matrix (already preprocessed).
        y: Training target vector.
        seed: Random seed, used for both CV fold assignment and sampling.
        config: Randomized search configuration (``n_iter``, ``cv_folds``,
            ``cv_repeats``, ``class_weight_options``).
        scoring: sklearn scoring string used to rank candidates (e.g. ``"roc_auc"``).

    Returns:
        The fitted ``RandomizedSearchCV`` object (``.best_params_``,
        ``.best_estimator_``, ``.cv_results_`` are all available).

    Raises:
        ModelTrainingError: If the search fails to fit.
    """
    cv = RepeatedStratifiedKFold(
        n_splits=config.cv_folds, n_repeats=config.cv_repeats, random_state=seed
    )
    search = RandomizedSearchCV(
        estimator=build_random_forest({}, seed),
        param_distributions=get_param_distributions(config.class_weight_options),
        n_iter=config.n_iter,
        scoring=scoring,
        cv=cv,
        random_state=seed,
        n_jobs=-1,
        refit=True,
        return_train_score=False,
    )

    logger.info(
        "Running RandomizedSearchCV: n_iter=%d, cv_folds=%d, cv_repeats=%d, scoring=%s",
        config.n_iter,
        config.cv_folds,
        config.cv_repeats,
        scoring,
    )
    try:
        search.fit(X, y)
    except ValueError as exc:
        raise ModelTrainingError(f"RandomizedSearchCV failed to fit: {exc}") from exc

    logger.info(
        "RandomizedSearchCV complete. Best score=%.4f, best params=%s",
        search.best_score_,
        search.best_params_,
    )
    return search


def build_grid_around_best(
    best_params: dict[str, Any], config: GridSearchConfig
) -> dict[str, list[Any]]:
    """Build a small Phase 2 grid centered on the Phase 1 winning point.

    Numeric hyperparameters are expanded to ``{best - span, best, best + span}``
    (clipped to a sane minimum); the remaining hyperparameters
    (``max_features``, ``bootstrap``, ``class_weight``) are held fixed at
    their Phase 1 winning value to keep the grid small and exhaustive search
    tractable — Phase 1 already searched those broadly.

    Args:
        best_params: ``RandomizedSearchCV.best_params_`` from Phase 1.
        config: Grid search configuration (spans + cv folds).

    Returns:
        A parameter grid suitable for ``GridSearchCV(param_grid=...)``.
    """

    def _int_span(center: int, span: int, min_value: int) -> list[int]:
        return sorted({max(min_value, center - span), center, center + span})

    if best_params["max_depth"] is None:
        max_depth_grid: list[int | None] = [None, 20, 30]
    else:
        max_depth_grid = list(_int_span(best_params["max_depth"], config.max_depth_span, 2))

    grid: dict[str, list[Any]] = {
        "n_estimators": _int_span(best_params["n_estimators"], config.n_estimators_span, 50),
        "max_depth": max_depth_grid,
        "min_samples_split": _int_span(
            best_params["min_samples_split"], config.min_samples_split_span, 2
        ),
        "min_samples_leaf": _int_span(
            best_params["min_samples_leaf"], config.min_samples_leaf_span, 1
        ),
        "max_features": [best_params["max_features"]],
        "bootstrap": [best_params["bootstrap"]],
        "class_weight": [best_params["class_weight"]],
    }

    n_combinations = 1
    for values in grid.values():
        n_combinations *= len(values)
    logger.info("Phase 2 grid built around best params: %s (%d combinations)", grid, n_combinations)
    return grid


def run_grid_search(
    X: Any,
    y: Any,
    seed: int,
    param_grid: dict[str, list[Any]],
    config: GridSearchConfig,
    scoring: str,
) -> GridSearchCV:
    """Run Phase 2: exhaustive GridSearchCV over the focused grid.

    Args:
        X: Training feature matrix (already preprocessed).
        y: Training target vector.
        seed: Random seed for CV fold assignment.
        param_grid: Grid built by ``build_grid_around_best``.
        config: Grid search configuration (``cv_folds``, ``cv_repeats``).
        scoring: sklearn scoring string, same metric used in Phase 1.

    Returns:
        The fitted ``GridSearchCV`` object.

    Raises:
        ModelTrainingError: If the search fails to fit.
    """
    cv = RepeatedStratifiedKFold(
        n_splits=config.cv_folds, n_repeats=config.cv_repeats, random_state=seed
    )
    search = GridSearchCV(
        estimator=build_random_forest({}, seed),
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=False,
    )

    logger.info(
        "Running GridSearchCV: cv_folds=%d, cv_repeats=%d, scoring=%s",
        config.cv_folds,
        config.cv_repeats,
        scoring,
    )
    try:
        search.fit(X, y)
    except ValueError as exc:
        raise ModelTrainingError(f"GridSearchCV failed to fit: {exc}") from exc

    logger.info(
        "GridSearchCV complete. Best score=%.4f, best params=%s",
        search.best_score_,
        search.best_params_,
    )
    return search
