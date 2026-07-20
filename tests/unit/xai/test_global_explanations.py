from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from loan_ai.xai.explainer import LoanExplainer
from loan_ai.xai.global_explanations import compute_pdp_ice, rank_global_feature_importance


def test_rank_global_feature_importance_sorts_by_mean_abs_shap() -> None:
    shap_values = np.array(
        [
            [1.0, -0.1, 0.0],
            [1.0, 0.1, 0.0],
            [-1.0, 0.0, 0.0],
        ]
    )
    feature_names = ["a", "b", "c"]

    ranked = rank_global_feature_importance(shap_values, feature_names)

    assert ranked["feature"].tolist() == ["a", "b", "c"]
    assert ranked["rank"].tolist() == [1, 2, 3]
    assert ranked["mean_abs_shap"].iloc[0] == pytest.approx(1.0)
    assert ranked["mean_shap"].iloc[0] == pytest.approx(1 / 3)


def test_compute_pdp_ice_shapes(loan_explainer: LoanExplainer) -> None:
    rng = np.random.RandomState(0)
    X = pd.DataFrame(
        rng.normal(size=(20, len(loan_explainer.feature_names))),
        columns=loan_explainer.feature_names,
    )
    feature = loan_explainer.feature_names[0]

    result = compute_pdp_ice(loan_explainer, X, feature, grid_resolution=5)

    assert result["feature"] == feature
    assert len(result["grid"]) == 5
    assert result["pdp"].shape == (5,)
    assert result["ice"].shape == (20, 5)
    assert ((result["pdp"] >= 0) & (result["pdp"] <= 1)).all()
