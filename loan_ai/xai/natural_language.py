"""Step 6: automatic natural-language explanation generation.

Deliberately **template-based, not LLM-generated**: every sentence is
built directly from verified numbers already computed elsewhere (SHAP
contributions, confidence, counterfactual search results), so the text can
never assert something the underlying computation didn't actually find --
important for a credit decision, where a hallucinated reason would be a
real compliance problem, not just a cosmetic one.
"""

from __future__ import annotations

from loan_ai.xai.counterfactual import CounterfactualResult
from loan_ai.xai.local_explanations import FeatureContribution, LocalExplanation

_CONFIDENCE_BANDS = [
    (0.85, "very high"),
    (0.70, "high"),
    (0.55, "moderate"),
    (0.40, "low"),
    (0.0, "very low"),
]


def confidence_band(value: float) -> str:
    """Map a [0, 1] score to a qualitative descriptor, for readable prose only.

    Purely cosmetic banding for natural-language text -- not a decision
    threshold (those live in Module 4/5's data-driven thresholds).
    """
    for cutoff, label in _CONFIDENCE_BANDS:
        if value >= cutoff:
            return label
    return _CONFIDENCE_BANDS[-1][1]


def format_feature_list(features: list[FeatureContribution]) -> str:
    names = [f.display_name for f in features]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _format_counterfactual_suggestions(counterfactual: CounterfactualResult) -> str:
    achieved = [o for o in counterfactual.single_feature_options if o.achieved]
    if achieved:
        best = achieved[0]
        direction = best.directions[0]
        return (
            f"The clearest path to approval is to {direction} "
            f"**{best.display_names[0]}** by roughly {best.relative_change:.0%}, "
            f"which the model estimates would raise the approval probability to "
            f"{best.resulting_proba_approve:.1%}."
        )
    if counterfactual.combined_option is not None and counterfactual.combined_option.achieved:
        combined = counterfactual.combined_option
        parts = [
            f"{d} **{n}**"
            for d, n in zip(combined.directions, combined.display_names, strict=True)
        ]
        return (
            f"No single change was enough on its own within a reasonable range; combining "
            f"{' and '.join(parts)} (each by roughly {combined.relative_change:.0%}) is "
            f"estimated to raise the approval probability to "
            f"{combined.resulting_proba_approve:.1%}."
        )
    return (
        "No combination of the currently actionable fields, within a reasonable range, was "
        "found to flip this decision -- a human reviewer should examine this case directly."
    )


def generate_local_explanation_text(
    local: LocalExplanation, counterfactual: CounterfactualResult | None = None
) -> str:
    """Generate a natural-language paragraph explaining one applicant's decision.

    Args:
        local: Output of :func:`~loan_ai.xai.local_explanations.explain_local`.
        counterfactual: Optional output of
            :func:`~loan_ai.xai.counterfactual.generate_counterfactual` --
            when provided and the applicant was rejected, adds a "suggested
            improvements" sentence.

    Returns:
        A multi-sentence Markdown-friendly explanation covering prediction,
        confidence, main contributing factors, risk factors, and (for a
        rejection) suggested improvements.
    """
    confidence_label = confidence_band(local.confidence)
    trust_label = confidence_band(local.trust_score)

    sentences = []
    if local.prediction == "Approved":
        positive_text = format_feature_list(local.top_positive_features)
        sentences.append(
            f"The application was **approved** with {confidence_label} confidence "
            f"(P(Approved) = {local.proba_approve:.1%})."
        )
        if positive_text:
            sentences.append(f"The main contributing factors were {positive_text}.")
        if local.top_negative_features:
            risk_text = format_feature_list(local.top_negative_features)
            sentences.append(
                f"Some residual risk factors were noted despite the approval: {risk_text}."
            )
    else:
        negative_text = format_feature_list(local.top_negative_features)
        sentences.append(
            f"The application was **rejected** with {confidence_label} confidence "
            f"(P(Rejected) = {local.proba_reject:.1%})."
        )
        if negative_text:
            sentences.append(f"The main risk factors were {negative_text}.")
        if local.top_positive_features:
            positive_text = format_feature_list(local.top_positive_features)
            sentences.append(f"Working in the applicant's favor: {positive_text}.")
        if counterfactual is not None:
            sentences.append(_format_counterfactual_suggestions(counterfactual))

    sentences.append(
        f"Model trust score: {local.trust_score:.2f} ({trust_label}), "
        f"composite uncertainty: {local.uncertainty_score:.2f}."
    )
    return " ".join(sentences)
