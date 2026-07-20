"""Step 6: ``AIDecisionAssistant`` -- the single public facade.

Wires together every other file in this package (memory, intent detection,
tool router, response builder) plus the eight tools, each bound to the
already-fitted Module 3/5/6 artifacts. This is the only class the future
Dashboard module needs to import from ``loan_ai.assistant``.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from loan_ai.assistant.business_rules import BusinessRulesEngine
from loan_ai.assistant.conversation import AssistantResponse, ConversationManager
from loan_ai.assistant.intent_detector import IntentDetector
from loan_ai.assistant.interfaces import LLMInterface, Tool, ToolResult
from loan_ai.assistant.memory import ConversationMemory
from loan_ai.assistant.response_builder import ResponseBuilder
from loan_ai.assistant.tool_router import ToolRouter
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
from loan_ai.calibration.metrics import compute_calibration_metrics
from loan_ai.human_ai.router import compute_exposure_threshold
from loan_ai.utils.config import (
    AssistantConfig,
    HumanAIConfig,
    load_human_ai_config,
    load_xai_config,
)
from loan_ai.utils.logging import get_logger
from loan_ai.xai.explainer import LoanExplainer

logger = get_logger(__name__)


def _compute_exposure_threshold(human_ai_config: HumanAIConfig) -> float:
    """Recompute Module 5's high-exposure loan-amount threshold from validation data."""
    processed_dir = human_ai_config.resolve(human_ai_config.data.processed_dir)
    val_df = pd.read_csv(processed_dir / human_ai_config.data.val_file)
    return compute_exposure_threshold(val_df, human_ai_config.business_rules.high_exposure_quantile)


def _compute_global_ece(explainer: LoanExplainer, human_ai_config: HumanAIConfig) -> float:
    """Recompute the model's test-set ECE, feeding Module 5's calibration-quality gate."""
    processed_dir = human_ai_config.resolve(human_ai_config.data.processed_dir)
    test_df = pd.read_csv(processed_dir / human_ai_config.data.test_file)
    target_column = human_ai_config.data.target_column
    X_test = test_df.drop(columns=[target_column])
    y_test = test_df[target_column].to_numpy()

    y_pred = explainer.model.predict(X_test)
    proba = explainer.model.predict_proba(X_test)
    proba_reject = proba[:, 1] if proba.ndim == 2 else proba
    metrics = compute_calibration_metrics(y_test, y_pred, proba_reject, n_bins=10)
    return float(metrics["ece"])


class AIDecisionAssistant:
    """The AI Decision Assistant's public entry point.

    Args:
        explainer: The fitted :class:`LoanExplainer` (Module 6).
        tool_router: The wired :class:`ToolRouter`, exposed for direct tool
            calls the dashboard needs outside of a conversation (e.g. a
            what-if panel).
        conversation_manager: Orchestrates conversation turns.
    """

    def __init__(
        self,
        explainer: LoanExplainer,
        tool_router: ToolRouter,
        conversation_manager: ConversationManager,
    ) -> None:
        self.explainer = explainer
        self.tool_router = tool_router
        self._conversation_manager = conversation_manager

    @classmethod
    def from_config(
        cls, config: AssistantConfig, llm: LLMInterface | None = None
    ) -> AIDecisionAssistant:
        """Build a fully-wired assistant from an :class:`AssistantConfig`.

        Args:
            config: The validated assistant configuration.
            llm: Optional future LLM provider (see ``interfaces.LLMInterface``).
                Always ``None`` today -- no concrete provider exists yet.

        Returns:
            A ready-to-use :class:`AIDecisionAssistant`.
        """
        xai_config = load_xai_config(
            config.resolve(config.xai_config_path), project_root=config.project_root
        )
        explainer = LoanExplainer.from_config(xai_config)

        human_ai_config = load_human_ai_config(
            config.resolve(config.human_ai_config_path), project_root=config.project_root
        )
        exposure_threshold = _compute_exposure_threshold(human_ai_config)
        ece = _compute_global_ece(explainer, human_ai_config)
        logger.info(
            "Assistant ready: exposure_threshold=%.4f, global test ECE=%.4f",
            exposure_threshold,
            ece,
        )

        policy_engine = BusinessRulesEngine(config.bank_policies)

        tools: dict[str, Tool] = {
            "prediction": PredictionTool(explainer),
            "explainability": ExplainabilityTool(
                explainer, top_k=xai_config.local_explanations.top_k_features
            ),
            "counterfactual": CounterfactualTool(explainer, xai_config.counterfactual),
            "what_if": WhatIfTool(explainer),
            "loan_policy": LoanPolicyTool(policy_engine),
            "risk_analysis": RiskAnalysisTool(explainer),
            "trust_score": TrustScoreTool(explainer),
            "human_routing": HumanRoutingTool(
                explainer,
                human_ai_config.cost_model,
                human_ai_config.business_rules,
                exposure_threshold,
                ece,
            ),
        }

        tool_router = ToolRouter(tools)
        conversation_manager = ConversationManager(
            intent_detector=IntentDetector(),
            tool_router=tool_router,
            response_builder=ResponseBuilder(llm=llm),
            memory=ConversationMemory(max_turns=config.memory_max_turns),
        )
        return cls(
            explainer=explainer, tool_router=tool_router, conversation_manager=conversation_manager
        )

    def ask(
        self, session_id: str, message: str, raw_applicant: dict[str, Any] | None = None
    ) -> AssistantResponse:
        """Ask the assistant a question, optionally setting the active applicant.

        Args:
            session_id: Identifies the conversation.
            message: The free-text question.
            raw_applicant: If provided, becomes the session's active applicant.

        Returns:
            An :class:`AssistantResponse`.
        """
        return self._conversation_manager.handle_message(session_id, message, raw_applicant)

    def what_if(self, session_id: str, overrides: dict[str, Any]) -> ToolResult:
        """Run the What-If tool directly against the session's active applicant.

        Args:
            session_id: Identifies the conversation.
            overrides: Raw field overrides (see
                :data:`~loan_ai.xai.explainer.RAW_INPUT_COLUMNS`).

        Returns:
            The :class:`ToolResult` from ``WhatIfTool``.
        """
        applicant = self._conversation_manager.get_active_applicant(session_id)
        if applicant is None:
            return ToolResult(
                tool_name="what_if", success=False, error="No active applicant for this session."
            )
        return self.tool_router.run_tool("what_if", applicant, overrides=overrides)
