"""Step 3: counterfactual explanations -- minimal actionable change for approval.

Answers "what is the minimum change required to obtain loan approval?" by
binary-searching, per actionable raw feature, the smallest change in the
domain-sensible direction (more income, less loan amount, ...) that lifts
the model's real predicted P(Approved) above a target threshold. The
*direction* tried for each feature is fixed by economic common sense (never
"decrease your income" or "increase your loan amount" as advice) -- but
whether that direction actually helps, and by how much, is always verified
with a real call to the final model, never assumed.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from loan_ai.utils.config import CounterfactualConfig
from loan_ai.xai.explainer import LoanExplainer
from loan_ai.xai.local_explanations import explain_local, humanize_feature_name

# +1: increasing the raw feature helps approval. -1: decreasing it helps.
# Fixed by domain sense, not searched -- these are the only directions it
# is sensible to recommend to a loan applicant.
_FEATURE_DIRECTION: dict[str, int] = {
    "income_annum": 1,
    "loan_amount": -1,
    "loan_term": 1,
    "residential_assets_value": 1,
    "commercial_assets_value": 1,
    "luxury_assets_value": 1,
    "bank_asset_value": 1,
}

# Fallback scale used only when an applicant's raw value is exactly zero
# (relative change is otherwise undefined / stuck at zero), roughly the
# dataset's typical order of magnitude for that field.
_TYPICAL_SCALE: dict[str, float] = {
    "income_annum": 5_000_000,
    "loan_amount": 15_000_000,
    "loan_term": 10,
    "residential_assets_value": 10_000_000,
    "commercial_assets_value": 8_000_000,
    "luxury_assets_value": 15_000_000,
    "bank_asset_value": 5_000_000,
}

_MIN_LOAN_TERM = 1.0


@dataclass
class CounterfactualOption:
    """One candidate recourse recommendation."""

    features: list[str]
    display_names: list[str]
    directions: list[str]
    original_values: list[float]
    suggested_values: list[float]
    relative_change: float
    resulting_proba_approve: float
    achieved: bool


@dataclass
class CounterfactualResult:
    """Full counterfactual analysis for one applicant."""

    already_approved: bool
    original_proba_approve: float
    target_proba_approve: float
    single_feature_options: list[CounterfactualOption]
    combined_option: CounterfactualOption | None


def _apply_change(
    raw_applicant: dict, features: list[str], directions: list[int], relative_change: float
) -> dict:
    """Return a copy of ``raw_applicant`` with each feature moved by ``relative_change``."""
    trial = dict(raw_applicant)
    for feature, direction in zip(features, directions, strict=True):
        original_value = float(raw_applicant[feature])
        base_scale = abs(original_value) if abs(original_value) > 1e-9 else _TYPICAL_SCALE[feature]
        new_value = original_value + direction * relative_change * base_scale
        new_value = max(new_value, _MIN_LOAN_TERM if feature == "loan_term" else 0.0)
        trial[feature] = new_value
    return trial


def _binary_search_minimal_change(
    explainer: LoanExplainer,
    raw_applicant: dict,
    features: list[str],
    target_proba_approve: float,
    config: CounterfactualConfig,
) -> tuple[bool, float, dict, float]:
    """Binary-search the smallest shared relative change reaching the target.

    Args:
        explainer: The fitted :class:`LoanExplainer`.
        raw_applicant: The applicant's current raw fields.
        features: Feature(s) to move together (length 1 for a single-feature
            option, length 2+ for a combined option).
        target_proba_approve: The P(Approved) threshold to reach.
        config: Search parameters.

    Returns:
        ``(achieved, relative_change, trial_applicant, resulting_proba_approve)``.
        If not achieved, ``relative_change`` is ``config.max_relative_change``
        (the largest change tried) and the returned probability is the best
        found.
    """
    directions = [_FEATURE_DIRECTION[f] for f in features]

    def _proba_approve_at(relative_change: float) -> tuple[float, dict]:
        trial = _apply_change(raw_applicant, features, directions, relative_change)
        proba_reject = explainer.predict_proba_from_raw(pd.DataFrame([trial]))[0]
        return 1 - proba_reject, trial

    lo, hi = 0.0, config.max_relative_change
    proba_hi, trial_hi = _proba_approve_at(hi)
    if proba_hi < target_proba_approve:
        return False, hi, trial_hi, proba_hi

    best_trial, best_proba = trial_hi, proba_hi
    for _ in range(config.max_search_iterations):
        mid = (lo + hi) / 2
        proba_mid, trial_mid = _proba_approve_at(mid)
        if proba_mid >= target_proba_approve:
            hi, best_trial, best_proba = mid, trial_mid, proba_mid
        else:
            lo = mid
        if hi - lo < config.search_tolerance:
            break
    return True, hi, best_trial, best_proba


def generate_counterfactual(
    explainer: LoanExplainer, raw_applicant: dict, config: CounterfactualConfig
) -> CounterfactualResult:
    """Find the minimal actionable change(s) needed to flip a rejection to approval.

    Args:
        explainer: The fitted :class:`LoanExplainer`.
        raw_applicant: The applicant's raw fields (see
            :data:`~loan_ai.xai.explainer.RAW_INPUT_COLUMNS`).
        config: Search parameters, including which raw features are
            considered actionable.

    Returns:
        A :class:`CounterfactualResult`. If the applicant is already
        approved with margin, ``already_approved=True`` and both option
        lists are empty.
    """
    local = explain_local(explainer, raw_applicant, top_k=len(config.actionable_features))
    target_proba_approve = 0.5 + config.target_probability_margin

    if local.proba_approve >= target_proba_approve:
        return CounterfactualResult(
            already_approved=True,
            original_proba_approve=local.proba_approve,
            target_proba_approve=target_proba_approve,
            single_feature_options=[],
            combined_option=None,
        )

    # Prioritize actionable features by how much they currently hurt this
    # applicant (largest negative contribution-to-approval first), so the
    # search tries the most promising lever first.
    processed_to_raw = {f"numeric__{raw}": raw for raw in config.actionable_features}
    priority = [
        processed_to_raw[row.feature]
        for row in local.contributions.itertuples(index=False)
        if row.feature in processed_to_raw
    ]

    single_options: list[CounterfactualOption] = []
    for feature in priority:
        achieved, relative_change, trial, resulting_proba = _binary_search_minimal_change(
            explainer, raw_applicant, [feature], target_proba_approve, config
        )
        single_options.append(
            CounterfactualOption(
                features=[feature],
                display_names=[humanize_feature_name(f"numeric__{feature}")],
                directions=["increase" if _FEATURE_DIRECTION[feature] > 0 else "decrease"],
                original_values=[float(raw_applicant[feature])],
                suggested_values=[float(trial[feature])],
                relative_change=relative_change,
                resulting_proba_approve=resulting_proba,
                achieved=achieved,
            )
        )

    achieved_options = [o for o in single_options if o.achieved]
    achieved_options.sort(key=lambda o: o.relative_change)
    single_options.sort(key=lambda o: (not o.achieved, o.relative_change))

    combined_option: CounterfactualOption | None = None
    if not achieved_options and len(priority) >= 2:
        top_two = priority[:2]
        achieved, relative_change, trial, resulting_proba = _binary_search_minimal_change(
            explainer, raw_applicant, top_two, target_proba_approve, config
        )
        combined_option = CounterfactualOption(
            features=top_two,
            display_names=[humanize_feature_name(f"numeric__{f}") for f in top_two],
            directions=["increase" if _FEATURE_DIRECTION[f] > 0 else "decrease" for f in top_two],
            original_values=[float(raw_applicant[f]) for f in top_two],
            suggested_values=[float(trial[f]) for f in top_two],
            relative_change=relative_change,
            resulting_proba_approve=resulting_proba,
            achieved=achieved,
        )

    return CounterfactualResult(
        already_approved=False,
        original_proba_approve=local.proba_approve,
        target_proba_approve=target_proba_approve,
        single_feature_options=single_options,
        combined_option=combined_option,
    )
