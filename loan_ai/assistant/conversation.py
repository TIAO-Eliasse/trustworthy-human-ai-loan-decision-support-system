"""Conversation Manager: orchestrates one turn end to end.

``handle_message`` is the only method the rest of the system needs:
resolve which applicant is being discussed (from the explicit argument or
session memory), detect intent, dispatch tools, build a response, and
record the turn -- in that fixed order, regardless of what eventually
generates the response text (template today, an LLM later).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from loan_ai.assistant.intent_detector import Intent, IntentDetector
from loan_ai.assistant.interfaces import ToolResult
from loan_ai.assistant.memory import ROLE_ASSISTANT, ROLE_USER, ConversationMemory
from loan_ai.assistant.response_builder import ResponseBuilder
from loan_ai.assistant.tool_router import ToolRouter

_NO_APPLICANT_TEXT = "Please select an applicant before asking a question."


@dataclass
class AssistantResponse:
    """The full result of one conversation turn."""

    text: str
    intent: Intent
    tool_results: dict[str, ToolResult]


class ConversationManager:
    """Orchestrates intent detection -> tool dispatch -> response building -> memory."""

    def __init__(
        self,
        intent_detector: IntentDetector,
        tool_router: ToolRouter,
        response_builder: ResponseBuilder,
        memory: ConversationMemory,
    ) -> None:
        self._intent_detector = intent_detector
        self._tool_router = tool_router
        self._response_builder = response_builder
        self._memory = memory

    def handle_message(
        self, session_id: str, message: str, raw_applicant: dict[str, Any] | None = None
    ) -> AssistantResponse:
        """Process one user message and return the assistant's response.

        Args:
            session_id: Identifies the conversation (a loan officer's session).
            message: The user's free-text question.
            raw_applicant: If provided, becomes the session's active
                applicant (e.g. the officer just opened this applicant's
                record); if omitted, the previously active applicant for
                this session is used.

        Returns:
            An :class:`AssistantResponse`.
        """
        if raw_applicant is not None:
            self._memory.set_active_applicant(session_id, raw_applicant)
        applicant = self._memory.get_active_applicant(session_id)
        self._memory.append_turn(session_id, ROLE_USER, message)

        if applicant is None:
            self._memory.append_turn(session_id, ROLE_ASSISTANT, _NO_APPLICANT_TEXT)
            return AssistantResponse(
                text=_NO_APPLICANT_TEXT, intent=Intent.UNKNOWN, tool_results={}
            )

        intent = self._intent_detector.detect(message)
        tool_results = self._tool_router.dispatch(intent, applicant)
        text = self._response_builder.build(intent, tool_results, message)

        self._memory.append_turn(session_id, ROLE_ASSISTANT, text)
        return AssistantResponse(text=text, intent=intent, tool_results=tool_results)

    def get_active_applicant(self, session_id: str) -> dict[str, Any] | None:
        """Return the applicant currently active in ``session_id``, if any."""
        return self._memory.get_active_applicant(session_id)
