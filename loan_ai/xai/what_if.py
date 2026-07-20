"""Step 4: interactive what-if simulation engine.

A thin, stateless wrapper around ``local_explanations.py``: given a
baseline applicant and a dict of field overrides, recompute everything
(prediction, probability, trust score, uncertainty, SHAP values) for the
modified applicant and report the deltas against the baseline. Stateless
and cheap enough per call to sit behind a dashboard slider -- no server-side
session state is needed, every call is a fresh, independent computation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from loan_ai.xai.explainer import RAW_INPUT_COLUMNS, LoanExplainer
from loan_ai.xai.local_explanations import LocalExplanation, explain_local


@dataclass
class WhatIfResult:
    """Baseline vs. modified applicant, with the key deltas pre-computed."""

    baseline: LocalExplanation
    modified: LocalExplanation
    overrides: dict[str, Any]
    proba_approve_delta: float
    trust_score_delta: float
    uncertainty_score_delta: float


def simulate(
    explainer: LoanExplainer, raw_applicant: dict, overrides: dict[str, Any], top_k: int = 5
) -> WhatIfResult:
    """Recompute the full local explanation after applying ``overrides``.

    Args:
        explainer: The fitted :class:`LoanExplainer`.
        raw_applicant: The baseline applicant's raw fields (see
            :data:`~loan_ai.xai.explainer.RAW_INPUT_COLUMNS`).
        overrides: ``{raw_field_name: new_value}`` for any subset of
            :data:`~loan_ai.xai.explainer.RAW_INPUT_COLUMNS` (e.g. Annual
            Income, Loan Amount, Loan Term, an asset value, Education,
            Self-employed status).
        top_k: How many top positive/negative features to report in each
            explanation.

    Returns:
        A :class:`WhatIfResult`.

    Raises:
        ValueError: If ``overrides`` contains a field that isn't a valid raw input.
    """
    unknown = set(overrides) - set(RAW_INPUT_COLUMNS)
    if unknown:
        raise ValueError(f"Unknown field(s) in overrides: {sorted(unknown)}")

    baseline = explain_local(explainer, raw_applicant, top_k=top_k)
    modified_applicant = {**raw_applicant, **overrides}
    modified = explain_local(explainer, modified_applicant, top_k=top_k)

    return WhatIfResult(
        baseline=baseline,
        modified=modified,
        overrides=overrides,
        proba_approve_delta=modified.proba_approve - baseline.proba_approve,
        trust_score_delta=modified.trust_score - baseline.trust_score,
        uncertainty_score_delta=modified.uncertainty_score - baseline.uncertainty_score,
    )
