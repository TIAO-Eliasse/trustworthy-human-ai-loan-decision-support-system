"""Predictive (Shannon) entropy of the predicted probability distribution.

Entropy measures the *total* predictive uncertainty carried by the
calibrated probability itself — a blend of aleatoric uncertainty (genuine
irreducible randomness in the outcome) and whatever epistemic uncertainty
already made its way into the averaged probability. It does not, by itself,
distinguish the two; ``variance.py``'s ensemble-disagreement measures are
what isolate the epistemic component specifically.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-15


def compute_predictive_entropy(
    y_proba_positive: np.ndarray, base: float | None = None
) -> np.ndarray:
    """Compute the Shannon entropy of a binary predicted probability.

    ``H(p) = -[p * log(p) + (1-p) * log(1-p)]``. Maximal (most uncertain) at
    ``p=0.5``, zero (fully certain) at ``p=0`` or ``p=1``.

    Args:
        y_proba_positive: Predicted probability of the positive class.
        base: Logarithm base. ``None`` (default) uses the natural log
            (entropy in nats, max value ``ln(2) ~= 0.693``); pass ``2`` for
            bits (max value 1.0).

    Returns:
        Entropy per sample, in ``[0, ln(2)]`` (nats) or ``[0, 1]`` (bits).
    """
    p = np.clip(np.asarray(y_proba_positive, dtype=float), _EPS, 1 - _EPS)
    entropy = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    if base is not None:
        entropy = entropy / np.log(base)
    return entropy


def max_entropy(base: float | None = None) -> float:
    """The maximum possible binary entropy (at p=0.5), in the given base.

    Used to min-max normalize entropy into [0, 1] for composite uncertainty
    scores (see ``report.py``).
    """
    value = np.log(2)
    if base is not None:
        value = value / np.log(base)
    return float(value)
