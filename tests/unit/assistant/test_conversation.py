from __future__ import annotations

from typing import Any

from loan_ai.assistant.conversation import ConversationManager
from loan_ai.assistant.intent_detector import Intent, IntentDetector
from loan_ai.assistant.interfaces import Tool, ToolResult
from loan_ai.assistant.memory import ROLE_ASSISTANT, ROLE_USER, ConversationMemory
from loan_ai.assistant.response_builder import ResponseBuilder
from loan_ai.assistant.tool_router import ToolRouter


class _StubPredictionTool(Tool):
    name = "prediction"
    description = "stub"

    def run(self, raw_applicant, **_):
        return ToolResult(
            tool_name="prediction",
            success=True,
            data={
                "prediction": "Approved",
                "proba_approve": 0.9,
                "proba_reject": 0.1,
                "confidence": 0.9,
            },
        )


class _RecordingToolRouter(ToolRouter):
    def __init__(self) -> None:
        super().__init__({})
        self.dispatch_calls: list[tuple[Intent, dict[str, Any]]] = []

    def dispatch(self, intent, raw_applicant, **extra):
        self.dispatch_calls.append((intent, raw_applicant))
        return {}


def _make_manager() -> tuple[ConversationManager, _RecordingToolRouter, ConversationMemory]:
    tool_router = _RecordingToolRouter()
    memory = ConversationMemory()
    manager = ConversationManager(
        intent_detector=IntentDetector(),
        tool_router=tool_router,
        response_builder=ResponseBuilder(llm=None),
        memory=memory,
    )
    return manager, tool_router, memory


def test_handle_message_without_applicant_asks_for_one() -> None:
    manager, tool_router, _ = _make_manager()

    response = manager.handle_message("s1", "Why was this rejected?")

    assert "select an applicant" in response.text
    assert tool_router.dispatch_calls == []


def test_handle_message_with_applicant_sets_active_context() -> None:
    manager, tool_router, memory = _make_manager()
    applicant = {"income_annum": 5_000_000}

    manager.handle_message("s1", "Why was this rejected?", raw_applicant=applicant)

    assert memory.get_active_applicant("s1") == applicant
    assert tool_router.dispatch_calls[0][1] == applicant


def test_handle_message_reuses_previously_set_applicant() -> None:
    manager, tool_router, _ = _make_manager()
    applicant = {"income_annum": 5_000_000}
    manager.handle_message("s1", "Why was this rejected?", raw_applicant=applicant)

    manager.handle_message("s1", "What is the confidence score?")

    assert tool_router.dispatch_calls[1][1] == applicant


def test_get_active_applicant_reflects_session_state() -> None:
    manager, _, _ = _make_manager()
    applicant = {"income_annum": 1}

    manager.handle_message("s1", "hi", raw_applicant=applicant)

    assert manager.get_active_applicant("s1") == applicant
    assert manager.get_active_applicant("s2") is None


def test_history_records_both_user_and_assistant_turns() -> None:
    manager, _, memory = _make_manager()

    manager.handle_message("s1", "Why was this rejected?", raw_applicant={"income_annum": 1})

    history = memory.get_history("s1")
    assert [t.role for t in history] == [ROLE_USER, ROLE_ASSISTANT]
    assert history[0].text == "Why was this rejected?"


def test_tool_results_are_returned_on_the_response() -> None:
    tool_router = ToolRouter({"prediction": _StubPredictionTool()})
    manager = ConversationManager(
        intent_detector=IntentDetector(),
        tool_router=tool_router,
        response_builder=ResponseBuilder(llm=None),
        memory=ConversationMemory(),
    )

    response = manager.handle_message(
        "s1", "What is the confidence score?", raw_applicant={"income_annum": 1}
    )

    assert "prediction" in response.tool_results
