from __future__ import annotations

import pytest

from loan_ai.assistant.interfaces import LLMInterface, Tool, ToolResult


def test_tool_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        Tool()  # type: ignore[abstract]


def test_llm_interface_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        LLMInterface()  # type: ignore[abstract]


def test_llm_interface_requires_all_four_methods() -> None:
    class Incomplete(LLMInterface):
        def generate_response(self, prompt, context):
            return ""

    with pytest.raises(TypeError):
        Incomplete()  # type: ignore[abstract]


def test_concrete_llm_interface_subclass_can_be_instantiated() -> None:
    class Complete(LLMInterface):
        def generate_response(self, prompt, context):
            return "response"

        def summarize(self, data):
            return "summary"

        def explain_prediction(self, explanation_data):
            return "explanation"

        def answer_question(self, question, context):
            return "answer"

    instance = Complete()
    assert instance.answer_question("q", {}) == "answer"


def test_tool_result_defaults() -> None:
    result = ToolResult(tool_name="x", success=True)

    assert result.data == {}
    assert result.error is None
