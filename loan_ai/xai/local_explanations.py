"""Step 2: local explanations -- why THIS applicant got THIS decision.

Every SHAP value here is computed for the "Rejected" (``y=1``) class (see
``explainer.py``), so a *positive* raw SHAP value pushes toward rejection.
That is the natural convention for the model, but the wrong one to show an
applicant or reviewer, who thinks in terms of "what helped me" / "what hurt
me". This module therefore reports contributions on a
**contribution-to-approval** scale (``= -shap_value``): positive means the
feature helped the applicant get approved, negative means it worked against
them -- flipped once, here, so every downstream consumer (natural language,
reports, plots) can use the intuitive sign without re-deriving it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from loan_ai.xai.explainer import LoanExplainer

# Human-readable labels for the model's 16 processed feature columns.
# Anything not listed falls back to a generic prettifier (see
# humanize_feature_name) so a future feature-set change never crashes here.
FEATURE_LABELS: dict[str, str] = {
    "numeric__no_of_dependents": "number of dependents",
    "numeric__income_annum": "annual income",
    "numeric__loan_amount": "loan amount",
    "numeric__loan_term": "loan term",
    "numeric__residential_assets_value": "residential assets value",
    "numeric__commercial_assets_value": "commercial assets value",
    "numeric__luxury_assets_value": "luxury assets value",
    "numeric__bank_asset_value": "bank assets value",
    "numeric__total_assets_value": "total assets value",
    "numeric__loan_to_income_ratio": "loan-to-income ratio",
    "numeric__asset_to_loan_ratio": "asset-to-loan ratio",
    "numeric__income_per_dependent": "income per dependent",
    "numeric__debt_service_ratio": "debt service ratio",
    "numeric__dependents_adjusted_burden": "dependents-adjusted debt burden",
    "categorical__education_Not Graduate": "education level (not graduate)",
    "categorical__self_employed_Yes": "self-employment status",
}


def humanize_feature_name(feature: str) -> str:
    """Map a processed feature column name to a human-readable label.

    Args:
        feature: A processed feature column name (e.g. ``"numeric__income_annum"``).

    Returns:
        The mapped label from :data:`FEATURE_LABELS`, or a generic fallback
        (prefix stripped, underscores replaced) for unmapped features.
    """
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    bare = feature.split("__", 1)[-1]
    return bare.replace("_", " ")


@dataclass
class FeatureContribution:
    """One feature's contribution to a single applicant's decision."""

    feature: str
    display_name: str
    contribution_to_approval: float
    processed_value: float


@dataclass
class LocalExplanation:
    """Full local explanation for one applicant (Step 2 requirements)."""

    prediction: str
    proba_approve: float
    proba_reject: float
    confidence: float
    uncertainty_score: float
    trust_score: float
    base_value_reject: float
    contributions: pd.DataFrame
    top_positive_features: list[FeatureContribution] = field(default_factory=list)
    top_negative_features: list[FeatureContribution] = field(default_factory=list)
    shap_values_reject: np.ndarray | None = None
    X_processed: pd.DataFrame | None = None


def explain_local(
    explainer: LoanExplainer, raw_row: pd.Series | dict, top_k: int = 5
) -> LocalExplanation:
    """Generate the full local explanation for a single applicant.

    Args:
        explainer: The fitted :class:`LoanExplainer`.
        raw_row: A single applicant's raw fields (see
            :data:`~loan_ai.xai.explainer.RAW_INPUT_COLUMNS`), as a Series or dict.
        top_k: How many top positive/negative features to report.

    Returns:
        A :class:`LocalExplanation`.
    """
    raw_df = pd.DataFrame([dict(raw_row)])
    outputs = explainer.explain(raw_df)
    shap_reject = explainer.shap_values_for_positive_class(outputs.X_processed)[0]
    base_value_reject = explainer.base_value_for_positive_class()

    contribution_to_approval = -shap_reject
    contributions = pd.DataFrame(
        {
            "feature": explainer.feature_names,
            "display_name": [humanize_feature_name(f) for f in explainer.feature_names],
            "contribution_to_approval": contribution_to_approval,
            "processed_value": outputs.X_processed.iloc[0].to_numpy(),
        }
    ).sort_values("contribution_to_approval", key=np.abs, ascending=False, ignore_index=True)

    positive = contributions[contributions["contribution_to_approval"] > 0].head(top_k)
    negative = contributions[contributions["contribution_to_approval"] < 0].sort_values(
        "contribution_to_approval"
    ).head(top_k)

    def _to_contributions(df: pd.DataFrame) -> list[FeatureContribution]:
        return [
            FeatureContribution(
                feature=row.feature,
                display_name=row.display_name,
                contribution_to_approval=float(row.contribution_to_approval),
                processed_value=float(row.processed_value),
            )
            for row in df.itertuples(index=False)
        ]

    return LocalExplanation(
        prediction=outputs.predicted_label[0],
        proba_approve=float(outputs.proba_approve[0]),
        proba_reject=float(outputs.proba_reject[0]),
        confidence=float(outputs.confidence[0]),
        uncertainty_score=float(outputs.uncertainty_score[0]),
        trust_score=float(outputs.trust_score[0]),
        base_value_reject=base_value_reject,
        contributions=contributions,
        top_positive_features=_to_contributions(positive),
        top_negative_features=_to_contributions(negative),
        shap_values_reject=shap_reject,
        X_processed=outputs.X_processed,
    )


def explain_local_batch(
    explainer: LoanExplainer, raw_df: pd.DataFrame, top_k: int = 5
) -> list[LocalExplanation]:
    """Generate local explanations for every row in ``raw_df``.

    A thin loop over :func:`explain_local` -- kept separate (rather than
    vectorizing internally) since batch SHAP computation is already handled
    efficiently by ``shap.TreeExplainer`` per call, and per-row explanations
    are what every downstream consumer (reports, dashboard) actually needs.
    """
    return [explain_local(explainer, row, top_k=top_k) for _, row in raw_df.iterrows()]
