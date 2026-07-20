from __future__ import annotations

from typing import Any

from loan_ai.assistant.intent_detector import Intent
from loan_ai.assistant.interfaces import LLMInterface, ToolResult
from loan_ai.assistant.response_builder import ResponseBuilder


def test_build_uses_template_when_no_llm_provided() -> None:
    builder = ResponseBuilder(llm=None)
    tool_results = {
        "prediction": ToolResult(
            tool_name="prediction",
            success=True,
            data={
                "prediction": "Approved",
                "proba_approve": 0.9,
                "proba_reject": 0.1,
                "confidence": 0.9,
            },
        )
    }

    text = builder.build(Intent.CONFIDENCE_SCORE, tool_results, "What is the confidence score?")

    assert "90.0%" in text


def test_build_falls_back_to_unknown_template_for_unmapped_intent() -> None:
    builder = ResponseBuilder(llm=None)

    text = builder.build(Intent.UNKNOWN, {}, "asdf")

    assert "not sure" in text


class _StubLLM(LLMInterface):
    def __init__(self) -> None:
        self.received_context: dict[str, Any] | None = None

    def generate_response(self, prompt, context):
        return "generated"

    def summarize(self, data):
        return "summary"

    def explain_prediction(self, explanation_data):
        return "explanation"

    def answer_question(self, question, context):
        self.received_context = context
        return f"LLM answer to: {question}"


def test_build_delegates_to_llm_when_provided() -> None:
    llm = _StubLLM()
    builder = ResponseBuilder(llm=llm)
    tool_results = {
        "prediction": ToolResult(
            tool_name="prediction",
            success=True,
            data={
                "prediction": "Approved",
                "proba_approve": 0.9,
                "proba_reject": 0.1,
                "confidence": 0.9,
            },
        )
    }

    text = builder.build(Intent.CONFIDENCE_SCORE, tool_results, "What is the confidence score?")

    assert text == "LLM answer to: What is the confidence score?"
    assert llm.received_context is not None
    assert llm.received_context["intent"] == Intent.CONFIDENCE_SCORE.value
    assert "90.0%" in llm.received_context["template_answer"]
    assert llm.received_context["tool_results"]["prediction"]["prediction"] == "Approved"
