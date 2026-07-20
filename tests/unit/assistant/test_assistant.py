from __future__ import annotations

from loan_ai.assistant.assistant import AIDecisionAssistant
from loan_ai.assistant.business_rules import BusinessRulesEngine
from loan_ai.assistant.conversation import ConversationManager
from loan_ai.assistant.intent_detector import IntentDetector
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
from loan_ai.utils.config import BusinessRulesConfig, CostModelConfig, CounterfactualConfig
from loan_ai.xai.explainer import LoanExplainer


def _build_assistant(
    loan_explainer: LoanExplainer,
    business_rules_engine: BusinessRulesEngine,
    counterfactual_config: CounterfactualConfig,
    cost_config: CostModelConfig,
    routing_business_config: BusinessRulesConfig,
) -> AIDecisionAssistant:
    tools = {
        "prediction": PredictionTool(loan_explainer),
        "explainability": ExplainabilityTool(loan_explainer, top_k=5),
        "counterfactual": CounterfactualTool(loan_explainer, counterfactual_config),
        "what_if": WhatIfTool(loan_explainer),
        "loan_policy": LoanPolicyTool(business_rules_engine),
        "risk_analysis": RiskAnalysisTool(loan_explainer),
        "trust_score": TrustScoreTool(loan_explainer),
        "human_routing": HumanRoutingTool(
            loan_explainer, cost_config, routing_business_config, exposure_threshold=1e9, ece=0.0
        ),
    }
    tool_router = ToolRouter(tools)
    conversation_manager = ConversationManager(
        intent_detector=IntentDetector(),
        tool_router=tool_router,
        response_builder=ResponseBuilder(llm=None),
        memory=ConversationMemory(),
    )
    return AIDecisionAssistant(
        explainer=loan_explainer, tool_router=tool_router, conversation_manager=conversation_manager
    )


def test_ask_answers_every_step3_example_question(
    loan_explainer,
    raw_applicant,
    business_rules_engine,
    counterfactual_config,
    cost_config,
    routing_business_config,
) -> None:
    assistant = _build_assistant(
        loan_explainer,
        business_rules_engine,
        counterfactual_config,
        cost_config,
        routing_business_config,
    )
    questions = [
        "Why was this application rejected?",
        "Why was it approved?",
        "Which features contributed the most?",
        "What is the confidence score?",
        "What is the uncertainty score?",
        "Why was this application sent to a human expert?",
        "What could the applicant improve?",
        "Summarize the decision.",
    ]

    first = assistant.ask("s1", questions[0], raw_applicant=raw_applicant)
    assert first.text
    assert first.intent is not None

    for question in questions[1:]:
        response = assistant.ask("s1", question)
        assert isinstance(response.text, str)
        assert len(response.text) > 0


def test_what_if_without_active_applicant_fails_gracefully(
    loan_explainer,
    business_rules_engine,
    counterfactual_config,
    cost_config,
    routing_business_config,
) -> None:
    assistant = _build_assistant(
        loan_explainer,
        business_rules_engine,
        counterfactual_config,
        cost_config,
        routing_business_config,
    )

    result = assistant.what_if("new_session", overrides={"income_annum": 1})

    assert result.success is False


def test_what_if_uses_active_applicant_from_conversation(
    loan_explainer,
    raw_applicant,
    business_rules_engine,
    counterfactual_config,
    cost_config,
    routing_business_config,
) -> None:
    assistant = _build_assistant(
        loan_explainer,
        business_rules_engine,
        counterfactual_config,
        cost_config,
        routing_business_config,
    )
    assistant.ask("s1", "hello", raw_applicant=raw_applicant)

    result = assistant.what_if("s1", overrides={"income_annum": raw_applicant["income_annum"] * 2})

    assert result.success
    assert "proba_approve_delta" in result.data
