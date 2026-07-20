"""Selective prediction: progressively rejecting uncertain predictions.

Builds on ``risk_analysis.py``'s raw coverage/risk curve, adding the
explicit selective-accuracy / selective-error framing (the standard
terminology in the selective classification literature — El-Yaniv &
Wiener, 2010) and a single-threshold evaluator used to report the three
data-driven decision thresholds from ``thresholds.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from loan_ai.uncertainty.risk_analysis import compute_risk_coverage_curve


def compute_selective_prediction_table(
    confidence: np.ndarray, correct: np.ndarray, n_thresholds: int = 100
) -> pd.DataFrame:
    """Build the full selective-prediction table across a threshold grid.

    Args:
        confidence: Confidence score per sample.
        correct: Correctness indicator per sample.
        n_thresholds: Number of threshold points.

    Returns:
        DataFrame with ``threshold``, ``coverage``, ``risk``,
        ``selective_accuracy`` (= 1 - risk), ``selective_error`` (= risk,
        kept as an explicit alias since the selective-prediction literature
        uses both names for the same quantity under 0-1 loss).
    """
    curve = compute_risk_coverage_curve(confidence, correct, n_thresholds)
    curve["selective_accuracy"] = 1 - curve["risk"]
    curve["selective_error"] = curve["risk"]
    return curve


def evaluate_at_threshold(
    confidence: np.ndarray, correct: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Evaluate coverage/risk/selective accuracy/error at one specific threshold.

    Used to report the concrete operating point of each data-driven
    decision threshold (Automatic / Human / Senior Expert) from
    ``thresholds.py``.

    Args:
        confidence: Confidence score per sample.
        correct: Correctness indicator per sample.
        threshold: The confidence cutoff to evaluate.

    Returns:
        Dict with ``threshold``, ``coverage``, ``n_retained``, ``risk``,
        ``selective_accuracy``, ``selective_error``.
    """
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    mask = confidence >= threshold
    n_retained = int(mask.sum())
    risk = float(1 - correct[mask].mean()) if n_retained else float("nan")
    return {
        "threshold": float(threshold),
        "coverage": float(mask.mean()),
        "n_retained": n_retained,
        "risk": risk,
        "selective_accuracy": 1 - risk if n_retained else float("nan"),
        "selective_error": risk,
    }
