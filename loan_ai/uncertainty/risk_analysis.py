"""Risk-coverage curve computation: the core selective-prediction diagnostic.

As the confidence threshold for "trust this prediction" rises, coverage
(the fraction of samples retained) falls and risk (the error rate among
retained samples) should fall too, if confidence is actually informative.
This module computes that curve and its area (AURC) as a single summary
statistic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_risk_coverage_curve(
    confidence: np.ndarray, correct: np.ndarray, n_thresholds: int = 100
) -> pd.DataFrame:
    """Compute coverage and risk across a grid of confidence thresholds.

    Args:
        confidence: Confidence score per sample.
        correct: Correctness indicator per sample (1 if the model's
            prediction matched the true label, else 0).
        n_thresholds: Number of threshold points spanning the observed
            confidence range.

    Returns:
        A DataFrame with columns ``threshold``, ``coverage``, ``risk``,
        sorted by ascending threshold (descending coverage).
    """
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    thresholds = np.linspace(confidence.min(), confidence.max(), n_thresholds)

    rows = []
    for threshold in thresholds:
        mask = confidence >= threshold
        coverage = float(mask.mean())
        risk = float(1 - correct[mask].mean()) if mask.any() else float("nan")
        rows.append({"threshold": threshold, "coverage": coverage, "risk": risk})
    return pd.DataFrame(rows)


def compute_aurc(risk_coverage_curve: pd.DataFrame) -> float:
    """Compute the Area Under the Risk-Coverage curve (AURC).

    A single scalar summarizing selective-prediction quality: lower is
    better (risk drops quickly as coverage is reduced). Computed via the
    trapezoidal rule over coverage (sorted ascending), ignoring thresholds
    where no samples were retained (risk undefined).

    Args:
        risk_coverage_curve: Output of :func:`compute_risk_coverage_curve`.

    Returns:
        AURC as a float in [0, 1].
    """
    valid = risk_coverage_curve.dropna(subset=["risk"]).sort_values("coverage")
    if len(valid) < 2:
        return float("nan")
    return float(np.trapezoid(valid["risk"], valid["coverage"]))
