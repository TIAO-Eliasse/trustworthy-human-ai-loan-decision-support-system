"""Ensemble-disagreement measures: the epistemic-uncertainty signal that
comes for free from Random Forest's many independently randomized trees.

Two distinct measures are computed, both requiring access to individual
trees (not just the ensemble-averaged ``predict_proba``):

- **Voting variance / disagreement**: uses each tree's *hard* class vote.
  If trees split, say, 60/40 on the predicted class for a sample, that's a
  direct signature of epistemic uncertainty invisible in the averaged
  probability alone.
- **Prediction variance**: uses each tree's own *soft* probability output.
  A finer-grained signal than the hard-vote variance, since two trees can
  agree on the predicted class (e.g. both > 0.5) while still disagreeing
  substantially on how confident they individually are.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from loan_ai.utils.exceptions import CalibrationError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)

# Theoretical maximum variance of a value bounded in [0, 1] (attained by a
# variable taking 0 or 1 each with probability 0.5) -- used to min-max
# normalize prediction variance into [0, 1] for composite uncertainty scores.
MAX_UNIT_VARIANCE = 0.25


def extract_random_forest(model: Any) -> RandomForestClassifier:
    """Unwrap a fitted ``RandomForestClassifier`` from a calibrated model.

    Handles three shapes:
      - ``model`` is already a ``RandomForestClassifier``.
      - ``model`` is a ``CalibratedClassifierCV`` wrapping a
        ``FrozenEstimator``-wrapped Random Forest (Module 3's
        ``best_calibrated_model.pkl``): the real fitted forest lives at
        ``model.calibrated_classifiers_[0].estimator.estimator``.
      - Anything else raises, rather than silently returning something wrong.

    Args:
        model: The model to unwrap.

    Returns:
        The underlying fitted ``RandomForestClassifier``.

    Raises:
        CalibrationError: If no Random Forest can be found inside ``model``.
    """
    if isinstance(model, RandomForestClassifier):
        return model

    try:
        calibrated_classifier = model.calibrated_classifiers_[0]
        inner = calibrated_classifier.estimator
        # FrozenEstimator (or a chain of wrappers) around the real forest.
        while hasattr(inner, "estimator") and not isinstance(inner, RandomForestClassifier):
            inner = inner.estimator
        if isinstance(inner, RandomForestClassifier):
            return inner
    except AttributeError:
        pass

    raise CalibrationError(
        f"Could not find a fitted RandomForestClassifier inside {type(model).__name__}"
    )


def _per_tree_positive_proba(rf: RandomForestClassifier, X: pd.DataFrame) -> np.ndarray:
    """Stack every tree's P(y=1) prediction for X into a (n_trees, n_samples) array."""
    positive_class_index = list(rf.classes_).index(1)
    return np.stack([tree.predict_proba(X)[:, positive_class_index] for tree in rf.estimators_])


def compute_ensemble_measures(rf: RandomForestClassifier, X: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute both ensemble-disagreement measures in a single tree pass.

    Args:
        rf: The fitted Random Forest (use :func:`extract_random_forest` first
            if starting from a calibrated model).
        X: Feature matrix to predict on.

    Returns:
        Dict with:
          - ``voting_variance``: Bernoulli variance ``p*(1-p)`` of the hard
            votes, where ``p`` is the fraction of trees voting positive.
            Max 0.25 (trees split exactly 50/50).
          - ``voting_disagreement``: fraction of trees voting *against* the
            majority class — 0 when unanimous, up to just under 0.5.
          - ``prediction_variance``: variance of the trees' individual soft
            P(y=1) outputs.
    """
    per_tree_proba = _per_tree_positive_proba(rf, X)  # (n_trees, n_samples)
    per_tree_vote = (per_tree_proba >= 0.5).astype(float)

    vote_fraction_positive = per_tree_vote.mean(axis=0)
    voting_variance = vote_fraction_positive * (1 - vote_fraction_positive)
    voting_disagreement = np.minimum(vote_fraction_positive, 1 - vote_fraction_positive)

    prediction_variance = per_tree_proba.var(axis=0)

    return {
        "voting_variance": voting_variance,
        "voting_disagreement": voting_disagreement,
        "prediction_variance": prediction_variance,
    }


def compute_voting_variance(rf: RandomForestClassifier, X: pd.DataFrame) -> np.ndarray:
    """Bernoulli variance of the trees' hard votes (see :func:`compute_ensemble_measures`)."""
    return compute_ensemble_measures(rf, X)["voting_variance"]


def compute_prediction_variance(rf: RandomForestClassifier, X: pd.DataFrame) -> np.ndarray:
    """Variance of the trees' individual soft P(y=1) outputs.

    See :func:`compute_ensemble_measures` for details.
    """
    return compute_ensemble_measures(rf, X)["prediction_variance"]
