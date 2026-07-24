"""Data loading and caching layer.

Every expensive operation (building the assistant/explainer, reading a
report file, explaining one applicant) goes through exactly one cached
function here. No page reads a file or calls a Module 3-6 function
directly -- this is what "avoid duplicated computations" and "cache
expensive operations" mean concretely in this codebase.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from loan_ai.assistant.assistant import AIDecisionAssistant
from loan_ai.assistant.business_rules import BusinessRulesEngine, default_bank_policies
from loan_ai.utils.config import (
    DashboardConfig,
    UncertaintyConfig,
    XAIConfig,
    load_dashboard_config,
    load_uncertainty_config,
    load_xai_config,
)
from loan_ai.utils.io import load_json
from loan_ai.xai.explainer import RAW_INPUT_COLUMNS, LoanExplainer
from loan_ai.xai.local_explanations import LocalExplanation, explain_local

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DASHBOARD_CONFIG_PATH = _PROJECT_ROOT / "configs" / "dashboard_config.yaml"


@st.cache_resource(show_spinner="Loading dashboard configuration...")
def get_dashboard_config() -> DashboardConfig:
    return load_dashboard_config(_DASHBOARD_CONFIG_PATH)


@st.cache_resource(show_spinner="Loading uncertainty configuration...")
def get_uncertainty_config() -> UncertaintyConfig:
    config = get_dashboard_config()
    return load_uncertainty_config(
        config.resolve(config.uncertainty_config_path), project_root=config.project_root
    )


@st.cache_resource(show_spinner=False)
def get_assistant_config():
    from loan_ai.utils.config import load_assistant_config

    config = get_dashboard_config()
    return load_assistant_config(
        config.resolve(config.assistant_config_path), project_root=config.project_root
    )


@st.cache_resource(show_spinner="Loading XAI configuration...")
def get_xai_config() -> XAIConfig:
    assistant_config = get_assistant_config()
    return load_xai_config(
        assistant_config.resolve(assistant_config.xai_config_path),
        project_root=assistant_config.project_root,
    )


@st.cache_resource(show_spinner="Building the AI Decision Assistant (this can take a moment)...")
def get_assistant() -> AIDecisionAssistant:
    """Build the assistant once per server process; every session shares it.

    Session isolation for conversation history is handled inside
    ``AIDecisionAssistant`` itself (keyed by session id), so sharing this
    one instance across browser sessions is safe and avoids reloading the
    model/pipeline per user.
    """
    return AIDecisionAssistant.from_config(get_assistant_config())


def get_explainer() -> LoanExplainer:
    return get_assistant().explainer


@st.cache_resource(show_spinner=False)
def get_policy_engine() -> BusinessRulesEngine:
    return BusinessRulesEngine(default_bank_policies())


@st.cache_data(show_spinner=False)
def load_json_report(path_str: str) -> dict[str, Any]:
    return load_json(Path(path_str))


@st.cache_data(show_spinner=False)
def load_csv_report(path_str: str) -> pd.DataFrame:
    return pd.read_csv(Path(path_str))


@st.cache_data(show_spinner=False)
def get_uncertainty_scores() -> pd.DataFrame:
    """Module 4's per-test-sample uncertainty profile (also the final model's raw predictions)."""
    uncertainty_config = get_uncertainty_config()
    path = uncertainty_config.resolve(uncertainty_config.reports.uncertainty_scores_path)
    return load_csv_report(str(path))


@st.cache_data(show_spinner=False)
def get_uncertainty_thresholds() -> dict[str, Any]:
    """Module 4's data-driven thresholds report, incl. the cost-optimal decision
    threshold and the uncertain-probability-band (see
    ``loan_ai.uncertainty.thresholds.find_optimal_threshold`` /
    ``find_uncertain_probability_band``)."""
    uncertainty_config = get_uncertainty_config()
    path = uncertainty_config.resolve(uncertainty_config.reports.thresholds_path)
    return load_json_report(str(path))


def explain_applicant(raw_applicant: dict[str, Any]) -> LocalExplanation:
    """Full local explanation for one applicant -- the single computation every
    Explanation/Uncertainty/Assistant page builds on, computed at most once
    per distinct applicant per session (Streamlit caches by argument value).
    """
    return _cached_explain_applicant(get_explainer(), raw_applicant)


@st.cache_data(show_spinner="Analyzing applicant...")
def _cached_explain_applicant(
    _explainer: LoanExplainer, raw_applicant: dict[str, Any]
) -> LocalExplanation:
    return explain_local(_explainer, raw_applicant, top_k=8)


def get_counterfactual(raw_applicant: dict[str, Any]):
    """Full counterfactual result (typed dataclass, not the Tool's flattened dict)."""
    return _cached_counterfactual(get_explainer(), raw_applicant)


@st.cache_data(show_spinner="Searching for the minimal change that flips this decision...")
def _cached_counterfactual(_explainer: LoanExplainer, raw_applicant: dict[str, Any]):
    xai_config = get_xai_config()
    from loan_ai.xai.counterfactual import generate_counterfactual

    return generate_counterfactual(_explainer, raw_applicant, xai_config.counterfactual)


def get_explainer_outputs(raw_applicant: dict[str, Any]):
    """Full ``ExplainerOutputs`` (entropy, voting disagreement, ...) for one applicant."""
    return _cached_explainer_outputs(get_explainer(), raw_applicant)


@st.cache_data(show_spinner=False)
def _cached_explainer_outputs(_explainer: LoanExplainer, raw_applicant: dict[str, Any]):
    return _explainer.explain(pd.DataFrame([raw_applicant]))


def run_what_if(raw_applicant: dict[str, Any], overrides: dict[str, Any]):
    """Full what-if result (typed dataclass) for the given overrides. Never cached --
    overrides are user-driven and cheap to recompute (a single model call)."""
    from loan_ai.xai.what_if import simulate

    return simulate(get_explainer(), raw_applicant, overrides, top_k=8)


def validate_raw_applicant(raw_applicant: dict[str, Any]) -> list[str]:
    """Basic sanity checks on a manually-entered applicant before running the pipeline."""
    errors = []
    missing = [f for f in RAW_INPUT_COLUMNS if f not in raw_applicant]
    if missing:
        errors.append(f"Missing field(s): {', '.join(missing)}")
        return errors
    if raw_applicant["income_annum"] <= 0:
        errors.append("Annual income must be greater than zero.")
    if raw_applicant["loan_amount"] <= 0:
        errors.append("Loan amount must be greater than zero.")
    if raw_applicant["loan_term"] <= 0:
        errors.append("Loan term must be greater than zero.")
    return errors
