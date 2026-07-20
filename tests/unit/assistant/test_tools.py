from __future__ import annotations

import pytest

from loan_ai.assistant.business_rules import BusinessRulesEngine
from loan_ai.assistant.tools import (
    CounterfactualTool,
    ExplainabilityTool,
    HumanRoutingTool,
    LoanPolicyTool,
    PredictionTool,
    RiskAnalysisTool,
    TrustScoreTool,
    WhatIfTool,
)
from loan_ai.utils.config import BusinessRulesConfig, CostModelConfig, CounterfactualConfig
from loan_ai.xai.explainer import LoanExplainer


def test_prediction_tool_returns_consistent_probabilities(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    result = PredictionTool(loan_explainer).run(raw_applicant=raw_applicant)

    assert result.success
    assert result.data["prediction"] in loan_explainer.target_classes
    assert result.data["proba_approve"] == pytest.approx(1 - result.data["proba_reject"])


def test_explainability_tool_returns_feature_lists(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    result = ExplainabilityTool(loan_explainer, top_k=3).run(raw_applicant=raw_applicant)

    assert result.success
    assert "top_positive_features" in result.data
    assert "top_negative_features" in result.data
    assert len(result.data["top_positive_features"]) <= 3


def test_counterfactual_tool_returns_valid_structure(
    loan_explainer: LoanExplainer, raw_applicant: dict, counterfactual_config: CounterfactualConfig
) -> None:
    tool = CounterfactualTool(loan_explainer, counterfactual_config)
    result = tool.run(raw_applicant=raw_applicant)

    assert result.success
    assert isinstance(result.data["already_approved"], bool)


def test_what_if_tool_reports_deltas(loan_explainer: LoanExplainer, raw_applicant: dict) -> None:
    result = WhatIfTool(loan_explainer).run(
        raw_applicant=raw_applicant, overrides={"income_annum": raw_applicant["income_annum"] * 2}
    )

    assert result.success
    assert "proba_approve_delta" in result.data


def test_what_if_tool_invalid_override_fails_gracefully(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    result = WhatIfTool(loan_explainer).run(
        raw_applicant=raw_applicant, overrides={"not_a_field": 1}
    )

    assert result.success is False
    assert result.error is not None


def test_loan_policy_tool_returns_evaluations(
    loan_explainer: LoanExplainer, raw_applicant: dict, business_rules_engine: BusinessRulesEngine
) -> None:
    result = LoanPolicyTool(business_rules_engine).run(raw_applicant=raw_applicant)

    assert result.success
    assert len(result.data["evaluations"]) > 0
    assert isinstance(result.data["all_passed"], bool)


def test_risk_analysis_tool_high_uncertainty_gets_high_band(loan_explainer: LoanExplainer) -> None:
    from loan_ai.assistant.tools import _risk_band

    assert _risk_band(0.9) == "high"
    assert _risk_band(0.5) == "moderate"
    assert _risk_band(0.3) == "low"
    assert _risk_band(0.1) == "very low"


def test_risk_analysis_tool_returns_uncertainty_fields(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    result = RiskAnalysisTool(loan_explainer).run(raw_applicant=raw_applicant)

    assert result.success
    assert 0 <= result.data["uncertainty_score"] <= 1
    assert result.data["risk_band"] in {"high", "moderate", "low", "very low"}


def test_trust_score_tool_returns_bounded_score(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    result = TrustScoreTool(loan_explainer).run(raw_applicant=raw_applicant)

    assert result.success
    assert 0 <= result.data["trust_score"] <= 1


def test_human_routing_tool_returns_a_valid_decision_state(
    loan_explainer: LoanExplainer,
    raw_applicant: dict,
    cost_config: CostModelConfig,
    routing_business_config: BusinessRulesConfig,
) -> None:
    tool = HumanRoutingTool(
        loan_explainer,
        cost_config,
        routing_business_config,
        exposure_threshold=1e9,
        ece=0.0,
    )

    result = tool.run(raw_applicant=raw_applicant)

    assert result.success
    assert result.data["decision_state"] in {
        "Automatic Approval",
        "Automatic Rejection",
        "Human Review",
        "Senior Expert Review",
    }


def test_human_routing_tool_high_ece_forces_review(
    loan_explainer: LoanExplainer,
    raw_applicant: dict,
    cost_config: CostModelConfig,
    routing_business_config: BusinessRulesConfig,
) -> None:
    tool = HumanRoutingTool(
        loan_explainer,
        cost_config,
        routing_business_config,
        exposure_threshold=1e9,
        ece=0.9,  # far above max_auto_ece -> calibration_quality_gate must fire
    )

    result = tool.run(raw_applicant=raw_applicant)

    assert result.success
    assert result.data["decision_state"] in {"Human Review", "Senior Expert Review"}
    assert "calibration_quality_gate" in result.data["triggered_business_rules"]


def test_tool_run_never_raises_on_missing_field(loan_explainer: LoanExplainer) -> None:
    result = PredictionTool(loan_explainer).run(raw_applicant={})

    assert result.success is False
    assert result.error is not None
