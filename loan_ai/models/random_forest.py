"""Random Forest model construction.

Kept deliberately thin: this module only knows how to *build* a
``RandomForestClassifier`` from parameters. Fitting, tuning, and evaluating
it are the responsibility of ``optimization.py``, ``trainer.py``, and
``evaluation/metrics.py`` respectively (single responsibility principle).
"""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier

from loan_ai.utils.config import RandomForestBaselineConfig
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


def build_random_forest(params: dict[str, Any], seed: int) -> RandomForestClassifier:
    """Build a ``RandomForestClassifier`` from an arbitrary parameter dict.

    Used both for the baseline model and as the estimator template handed
    to ``RandomizedSearchCV``/``GridSearchCV`` in ``optimization.py``.

    Args:
        params: Random Forest constructor parameters (e.g. ``n_estimators``,
            ``max_depth``, ``class_weight``, ...).
        seed: Random state for reproducibility. Always takes precedence over
            any ``random_state`` key present in ``params``, so a single
            config seed governs every model built in this pipeline.

    Returns:
        An unfitted ``RandomForestClassifier``.
    """
    model_params = {**params, "random_state": seed, "n_jobs": -1}
    return RandomForestClassifier(**model_params)


def build_baseline_random_forest(
    config: RandomForestBaselineConfig, seed: int
) -> RandomForestClassifier:
    """Build the baseline Random Forest from the configured default hyperparameters.

    This is evaluated *before* any hyperparameter optimization, to establish
    a reference point that the tuned model must beat to justify the extra
    complexity/compute of tuning.

    Args:
        config: Baseline hyperparameter configuration.
        seed: Random state for reproducibility.

    Returns:
        An unfitted ``RandomForestClassifier`` with baseline hyperparameters.
    """
    params = config.model_dump()
    logger.info("Building baseline Random Forest with params: %s", params)
    return build_random_forest(params, seed)
