"""Confidence-family uncertainty measures: confidence score and margin.

Both are properties of a *single* prediction's probability vector, computed
independently of the model internals (unlike the ensemble-disagreement
measures in ``variance.py``, which need the individual trees).
"""

from __future__ import annotations

import numpy as np


def compute_confidence(y_proba_positive: np.ndarray) -> np.ndarray:
    """Confidence score: the predicted probability of the *predicted* class.

    For binary classification this is ``max(p, 1-p)``, always in [0.5, 1.0].
    A high confidence score means the model strongly favors one class over
    the other for this sample — it says nothing about whether that favored
    class is actually correct (see ``entropy.py`` / ``variance.py`` for
    measures that can catch a confidently wrong prediction).

    Args:
        y_proba_positive: Predicted probability of the positive class.

    Returns:
        Confidence score per sample, in [0.5, 1.0].
    """
    p = np.asarray(y_proba_positive, dtype=float)
    return np.maximum(p, 1 - p)


def compute_margin_confidence(y_proba_positive: np.ndarray) -> np.ndarray:
    """Margin confidence: gap between the two class probabilities.

    For binary classification, ``|p - (1-p)| = |2p - 1|`` — a monotonic
    rescaling of ``compute_confidence`` into [0, 1] instead of [0.5, 1], but
    conceptually distinct and reported separately because it generalizes
    directly to multi-class problems (top-1 probability minus top-2
    probability), unlike the binary-specific ``max(p, 1-p)`` framing.

    Args:
        y_proba_positive: Predicted probability of the positive class.

    Returns:
        Margin confidence per sample, in [0, 1].
    """
    p = np.asarray(y_proba_positive, dtype=float)
    return np.abs(2 * p - 1)
