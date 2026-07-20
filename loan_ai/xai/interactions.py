"""Step 5: feature interaction analysis via SHAP interaction values.

SHAP interaction values decompose each pairwise interaction's contribution
separately from the two features' individual (main) effects -- unlike PDP,
which can only show *that* two features jointly affect the prediction, not
*how much* of that is a genuine interaction versus their two main effects
happening to co-occur.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from loan_ai.xai.explainer import LoanExplainer
from loan_ai.xai.local_explanations import humanize_feature_name


def compute_shap_interaction_values(explainer: LoanExplainer, X: pd.DataFrame) -> np.ndarray:
    """Compute pairwise SHAP interaction values for the "Rejected" class.

    Args:
        explainer: The fitted :class:`LoanExplainer`.
        X: Processed feature matrix. Kept small by the caller (see
            ``configs/xai_no_cibil_extended.yaml``'s
            ``interactions.n_interaction_samples``) -- interaction values
            cost quadratically more than plain SHAP values in the number of
            features.

    Returns:
        Array of shape ``(n_samples, n_features, n_features)``. Symmetric
        in the last two axes; the diagonal is each feature's main effect
        with all interactions removed.
    """
    raw = np.asarray(explainer.shap_explainer.shap_interaction_values(X))
    if raw.ndim == 4:  # (n_samples, n_features, n_features, n_classes)
        raw = raw[:, :, :, 1]
    return raw


def top_interacting_pairs(
    interaction_values: np.ndarray, feature_names: list[str], top_k: int = 10
) -> pd.DataFrame:
    """Rank feature pairs by mean absolute interaction strength.

    Args:
        interaction_values: Output of :func:`compute_shap_interaction_values`.
        feature_names: Feature names, matching the last two axes' order.
        top_k: How many top pairs to return.

    Returns:
        DataFrame with ``feature_a``, ``feature_b``, ``display_a``,
        ``display_b``, ``mean_abs_interaction``, sorted descending. Only
        off-diagonal (genuine pairwise) entries are considered -- the
        diagonal is a main effect, not an interaction.
    """
    mean_abs = np.abs(interaction_values).mean(axis=0)
    n_features = len(feature_names)

    rows = []
    for i in range(n_features):
        for j in range(i + 1, n_features):
            # Interaction strength is split across [i,j] and [j,i] by
            # construction (they sum to the total pairwise effect); combine
            # them into one number per unique pair.
            strength = mean_abs[i, j] + mean_abs[j, i]
            rows.append(
                {
                    "feature_a": feature_names[i],
                    "feature_b": feature_names[j],
                    "display_a": humanize_feature_name(feature_names[i]),
                    "display_b": humanize_feature_name(feature_names[j]),
                    "mean_abs_interaction": strength,
                }
            )
    table = pd.DataFrame(rows).sort_values(
        "mean_abs_interaction", ascending=False, ignore_index=True
    )
    return table.head(top_k)


def interaction_summary_text(top_pairs: pd.DataFrame) -> str:
    """Short narrative summary of the top interacting feature pairs.

    Args:
        top_pairs: Output of :func:`top_interacting_pairs`.

    Returns:
        A multi-line Markdown-friendly summary string.
    """
    if top_pairs.empty:
        return "No feature interactions were computed."

    lines = ["The strongest feature interactions found are:"]
    for rank, row in enumerate(top_pairs.itertuples(index=False), start=1):
        lines.append(
            f"{rank}. **{row.display_a}** x **{row.display_b}** "
            f"(mean |interaction| = {row.mean_abs_interaction:.4f})"
        )
    return "\n".join(lines)
