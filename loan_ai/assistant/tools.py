"""Step 2: internal tools.

Every tool wraps exactly one existing, already-tested capability from
Modules 3-6 (or the new bank-policy engine) behind the uniform
:class:`~loan_ai.assistant.interfaces.Tool` contract. No tool reimplements
prediction, calibration, uncertainty, routing, or explanation logic --
each is a thin adapter that calls the real pipeline and packages the
result as structured data (:class:`~loan_ai.assistant.interfaces.ToolResult`),
never free text.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import pandas as pd

from loan_ai.assistant.business_rules import BusinessRulesEngine
from loan_ai.assistant.interfaces import Tool, ToolResult
from loan_ai.human_ai.decision_policy import make_routing_decisions
from loan_ai.utils.config import BusinessRulesConfig as RoutingBusinessRulesConfig
from loan_ai.utils.config import CostModelConfig, CounterfactualConfig
from loan_ai.xai.counterfactual import generate_counterfactual
from loan_ai.xai.explainer import LoanExplainer
from loan_ai.xai.local_explanations import explain_local
from loan_ai.xai.natural_language import confidence_band
from loan_ai.xai.what_if import simulate as what_if_simulate

# Bands for the *uncertainty* score itself (higher = riskier) -- deliberately
# separate from natural_language.confidence_band, whose labels describe how
# *confident/good* a [0, 1] score is, the opposite polarity from "risk".
_RISK_BANDS = [
    (0.70, "high"),
    (0.45, "moderate"),
    (0.25, "low"),
    (0.0, "very low"),
]


def _risk_band(uncertainty: float) -> str:
    for cutoff, label in _RISK_BANDS:
        if uncertainty >= cutoff:
            return label
    return _RISK_BANDS[-1][1]


def _run_safely(tool_name: str, fn: Any) -> ToolResult:
    """Shared try/except wrapper so a bad input degrades to a ToolResult, never a crash."""
    try:
        data = fn()
        return ToolResult(tool_name=tool_name, success=True, data=data)
    except Exception as exc:  # noqa: BLE001 -- deliberately broad: any tool failure must degrade gracefully
        return ToolResult(tool_name=tool_name, success=False, error=str(exc))


class PredictionTool(Tool):
    """Final prediction and probabilities for one applicant (Module 3's model)."""

    name = "prediction"
    description = "Returns the model's prediction and approval/rejection probabilities."

    def __init__(self, explainer: LoanExplainer) -> None:
        self._explainer = explainer

    def run(self, raw_applicant: dict[str, Any], **_: Any) -> ToolResult:
        def _compute() -> dict[str, Any]:
            outputs = self._explainer.explain(pd.DataFrame([raw_applicant]))
            return {
                "prediction": outputs.predicted_label[0],
                "proba_approve": float(outputs.proba_approve[0]),
                "proba_reject": float(outputs.proba_reject[0]),
                "confidence": float(outputs.confidence[0]),
            }

        return _run_safely(self.name, _compute)


class ExplainabilityTool(Tool):
    """Local SHAP-based explanation for one applicant (Module 6)."""

    name = "explainability"
    description = "Returns the top positive/negative contributing features for a prediction."

    def __init__(self, explainer: LoanExplainer, top_k: int = 5) -> None:
        self._explainer = explainer
        self._top_k = top_k

    def run(self, raw_applicant: dict[str, Any], **_: Any) -> ToolResult:
        def _compute() -> dict[str, Any]:
            local = explain_local(self._explainer, raw_applicant, top_k=self._top_k)
            return {
                "prediction": local.prediction,
                "proba_approve": local.proba_approve,
                "top_positive_features": [asdict(f) for f in local.top_positive_features],
                "top_negative_features": [asdict(f) for f in local.top_negative_features],
            }

        return _run_safely(self.name, _compute)


class CounterfactualTool(Tool):
    """Minimal-change recourse recommendations for one applicant (Module 6)."""

    name = "counterfactual"
    description = "Returns the minimal change(s) that would flip a rejection to approval."

    def __init__(
        self, explainer: LoanExplainer, counterfactual_config: CounterfactualConfig
    ) -> None:
        self._explainer = explainer
        self._config = counterfactual_config

    def run(self, raw_applicant: dict[str, Any], **_: Any) -> ToolResult:
        def _compute() -> dict[str, Any]:
            result = generate_counterfactual(self._explainer, raw_applicant, self._config)
            return {
                "already_approved": result.already_approved,
                "original_proba_approve": result.original_proba_approve,
                "target_proba_approve": result.target_proba_approve,
                "single_feature_options": [asdict(o) for o in result.single_feature_options],
                "combined_option": (
                    asdict(result.combined_option) if result.combined_option else None
                ),
            }

        return _run_safely(self.name, _compute)


class WhatIfTool(Tool):
    """Recompute prediction/trust/uncertainty after hypothetical field changes (Module 6)."""

    name = "what_if"
    description = "Recomputes the decision after applying hypothetical changes to applicant fields."

    def __init__(self, explainer: LoanExplainer) -> None:
        self._explainer = explainer

    def run(
        self, raw_applicant: dict[str, Any], overrides: dict[str, Any] | None = None, **_: Any
    ) -> ToolResult:
        def _compute() -> dict[str, Any]:
            result = what_if_simulate(self._explainer, raw_applicant, overrides or {})
            return {
                "overrides": result.overrides,
                "baseline_proba_approve": result.baseline.proba_approve,
                "modified_proba_approve": result.modified.proba_approve,
                "proba_approve_delta": result.proba_approve_delta,
                "trust_score_delta": result.trust_score_delta,
                "uncertainty_score_delta": result.uncertainty_score_delta,
            }

        return _run_safely(self.name, _compute)


class LoanPolicyTool(Tool):
    """Checks an applicant against the bank's configured policy rules."""

    name = "loan_policy"
    description = "Checks whether an applicant satisfies the bank's configured lending policies."

    def __init__(self, engine: BusinessRulesEngine) -> None:
        self._engine = engine

    def run(self, raw_applicant: dict[str, Any], **_: Any) -> ToolResult:
        def _compute() -> dict[str, Any]:
            evaluations = self._engine.evaluate(raw_applicant)
            return {
                "evaluations": [asdict(e) for e in evaluations],
                "all_passed": all(e.passed for e in evaluations),
                "blocking_failures": [
                    e.name for e in evaluations if not e.passed and e.severity == "blocking"
                ],
            }

        return _run_safely(self.name, _compute)


class RiskAnalysisTool(Tool):
    """Composite risk profile for one applicant (Module 4's uncertainty measures)."""

    name = "risk_analysis"
    description = "Returns the uncertainty score, tree disagreement, and a qualitative risk band."

    def __init__(self, explainer: LoanExplainer) -> None:
        self._explainer = explainer

    def run(self, raw_applicant: dict[str, Any], **_: Any) -> ToolResult:
        def _compute() -> dict[str, Any]:
            outputs = self._explainer.explain(pd.DataFrame([raw_applicant]))
            uncertainty = float(outputs.uncertainty_score[0])
            return {
                "uncertainty_score": uncertainty,
                "entropy": float(outputs.entropy[0]),
                "voting_disagreement": float(outputs.voting_disagreement[0]),
                "risk_band": _risk_band(uncertainty),
            }

        return _run_safely(self.name, _compute)


class TrustScoreTool(Tool):
    """Composite trust score for one applicant (Module 6)."""

    name = "trust_score"
    description = "Returns the composite trust score and a qualitative band."

    def __init__(self, explainer: LoanExplainer) -> None:
        self._explainer = explainer

    def run(self, raw_applicant: dict[str, Any], **_: Any) -> ToolResult:
        def _compute() -> dict[str, Any]:
            outputs = self._explainer.explain(pd.DataFrame([raw_applicant]))
            trust = float(outputs.trust_score[0])
            return {"trust_score": trust, "trust_band": confidence_band(trust)}

        return _run_safely(self.name, _compute)


class HumanRoutingTool(Tool):
    """Human-AI collaboration routing decision for one applicant (Module 5)."""

    name = "human_routing"
    description = "Returns the Automatic/Human/Senior-review routing decision and why."

    def __init__(
        self,
        explainer: LoanExplainer,
        cost_config: CostModelConfig,
        routing_business_config: RoutingBusinessRulesConfig,
        exposure_threshold: float,
        ece: float,
    ) -> None:
        self._explainer = explainer
        self._cost_config = cost_config
        self._business_config = routing_business_config
        self._exposure_threshold = exposure_threshold
        self._ece = ece

    def run(self, raw_applicant: dict[str, Any], **_: Any) -> ToolResult:
        def _compute() -> dict[str, Any]:
            outputs = self._explainer.explain(pd.DataFrame([raw_applicant]))
            loan_amount_scaled = outputs.X_processed["numeric__loan_amount"].to_numpy()
            decision = make_routing_decisions(
                p_reject=outputs.proba_reject,
                uncertainty_score=outputs.uncertainty_score,
                voting_disagreement=outputs.voting_disagreement,
                loan_amount=loan_amount_scaled,
                exposure_threshold=self._exposure_threshold,
                ece=self._ece,
                cost_config=self._cost_config,
                business_config=self._business_config,
            )
            triggered_rules = [
                rule for rule, mask in decision.business_rules.triggered.items() if bool(mask[0])
            ]
            return {
                "decision_state": str(decision.decision_state[0]),
                "cost_minimizing_action": str(decision.cost_minimizing_action[0]),
                "min_expected_cost": float(decision.min_expected_cost[0]),
                "triggered_business_rules": triggered_rules,
            }

        return _run_safely(self.name, _compute)
