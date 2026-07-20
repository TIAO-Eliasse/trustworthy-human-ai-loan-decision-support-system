from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from loan_ai.xai.explainer import LoanExplainer
from loan_ai.xai.interactions import compute_shap_interaction_values, top_interacting_pairs


def test_top_interacting_pairs_ranks_by_combined_off_diagonal_strength() -> None:
    # 3 features, 2 samples. Pair (0,1) has the strongest interaction.
    interaction_values = np.array(
        [
            [[0.1, 0.5, 0.0], [0.5, 0.1, 0.0], [0.0, 0.0, 0.1]],
            [[0.1, 0.4, 0.0], [0.4, 0.1, 0.0], [0.0, 0.0, 0.1]],
        ]
    )
    feature_names = ["a", "b", "c"]

    top_pairs = top_interacting_pairs(interaction_values, feature_names, top_k=3)

    assert len(top_pairs) == 3  # 3 choose 2
    top_row = top_pairs.iloc[0]
    assert {top_row["feature_a"], top_row["feature_b"]} == {"a", "b"}
    assert top_row["mean_abs_interaction"] == pytest.approx(0.45 + 0.45)


def test_top_interacting_pairs_respects_top_k() -> None:
    interaction_values = np.zeros((5, 4, 4))
    feature_names = ["a", "b", "c", "d"]

    top_pairs = top_interacting_pairs(interaction_values, feature_names, top_k=2)

    assert len(top_pairs) == 2


def test_compute_shap_interaction_values_shape_and_symmetry(loan_explainer: LoanExplainer) -> None:
    rng = np.random.RandomState(0)
    n_features = len(loan_explainer.feature_names)
    X = pd.DataFrame(rng.normal(size=(5, n_features)), columns=loan_explainer.feature_names)

    interaction_values = compute_shap_interaction_values(loan_explainer, X)

    assert interaction_values.shape == (5, n_features, n_features)
    # SHAP interaction values are symmetric in the last two axes by construction.
    assert interaction_values == pytest.approx(interaction_values.transpose(0, 2, 1), abs=1e-6)
