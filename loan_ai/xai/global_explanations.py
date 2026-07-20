"""Step 1: global explanations -- how the model behaves in aggregate.

Three complementary views, each with different strengths (see README for
the full comparison): SHAP-based global feature ranking (exact, additive,
also the basis of every local explanation), and PDP/ICE (marginal
model-behavior curves via ``sklearn.inspection.partial_dependence``).

Global plots here operate in the model's native (scaled/encoded) feature
space, since they are aggregate diagnostic views over many samples, not
recommendations to one applicant -- unlike ``what_if.py`` and
``counterfactual.py``, which deliberately work in raw, human-readable units.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence

from loan_ai.xai.explainer import LoanExplainer


def rank_global_feature_importance(
    shap_values: np.ndarray, feature_names: list[str]
) -> pd.DataFrame:
    """Rank every feature by its global SHAP contribution.

    Args:
        shap_values: SHAP values for the "Rejected" class, shape
            ``(n_samples, n_features)`` (see
            :meth:`~loan_ai.xai.explainer.LoanExplainer.shap_values_for_positive_class`).
        feature_names: Feature names, in the same column order as ``shap_values``.

    Returns:
        DataFrame with one row per feature, sorted by ``mean_abs_shap``
        descending (the standard SHAP global-importance ranking):
        ``feature``, ``mean_abs_shap`` (overall contribution magnitude),
        ``mean_shap`` (signed average -- positive means the feature
        typically pushes *toward* Rejected), ``rank``.
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_signed = shap_values.mean(axis=0)
    table = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": mean_abs, "mean_shap": mean_signed}
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    table["rank"] = np.arange(1, len(table) + 1)
    return table


def compute_pdp_ice(
    explainer: LoanExplainer,
    X: pd.DataFrame,
    feature: str,
    grid_resolution: int = 20,
) -> dict[str, Any]:
    """Compute both Partial Dependence (PDP) and Individual Conditional
    Expectation (ICE) curves for one feature in a single pass.

    Args:
        explainer: The fitted :class:`LoanExplainer` (uses ``explainer.model``,
            the final production model, not the unwrapped Random Forest --
            PDP/ICE need real ``predict_proba`` calls, not SHAP).
        X: Processed feature matrix to compute curves over.
        feature: Column name in ``X`` to vary.
        grid_resolution: Number of grid points along ``feature``'s observed range.

    Returns:
        Dict with ``grid`` (the swept feature values), ``pdp`` (the averaged
        curve, one value per grid point -- P(Rejected)), and ``ice`` (one
        curve per sample, shape ``(n_samples, grid_resolution)``).
    """
    result = partial_dependence(
        explainer.model,
        X,
        features=[feature],
        kind="both",
        grid_resolution=grid_resolution,
        response_method="predict_proba",
    )
    return {
        "feature": feature,
        "grid": result["grid_values"][0],
        "pdp": result["average"][0],
        "ice": result["individual"][0],
    }


def compute_pdp_ice_for_top_features(
    explainer: LoanExplainer,
    X: pd.DataFrame,
    ranked_features: pd.DataFrame,
    top_n: int,
    grid_resolution: int = 20,
) -> dict[str, dict[str, Any]]:
    """Compute PDP/ICE for the top-N SHAP-ranked features.

    Args:
        explainer: The fitted :class:`LoanExplainer`.
        X: Processed feature matrix.
        ranked_features: Output of :func:`rank_global_feature_importance`.
        top_n: How many top-ranked features to compute curves for.
        grid_resolution: Number of grid points per feature.

    Returns:
        Dict keyed by feature name, each value the output of :func:`compute_pdp_ice`.
    """
    top_features = ranked_features["feature"].head(top_n).tolist()
    return {
        feature: compute_pdp_ice(explainer, X, feature, grid_resolution)
        for feature in top_features
    }
