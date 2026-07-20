"""Step 4: Response Builder.

Maps a detected :class:`Intent` to the matching template function in
``templates.py``. This is the seam described in the module's architecture:
``AIDecisionAssistant`` accepts an optional ``llm: LLMInterface | None``
(see ``assistant.py``) -- when one is eventually provided, this class can
ask it to rephrase the same structured ``tool_results`` instead of calling
a template, with every other file in this package unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from loan_ai.assistant import templates
from loan_ai.assistant.intent_detector import Intent
from loan_ai.assistant.interfaces import LLMInterface, ToolResult

_TEMPLATES: dict[Intent, Callable[[dict[str, ToolResult]], str]] = {
    Intent.WHY_REJECTED: templates.why_rejected,
    Intent.WHY_APPROVED: templates.why_approved,
    Intent.TOP_FEATURES: templates.top_features,
    Intent.CONFIDENCE_SCORE: templates.confidence_score,
    Intent.UNCERTAINTY_SCORE: templates.uncertainty_score,
    Intent.TRUST_SCORE: templates.trust_score,
    Intent.WHY_HUMAN_REVIEW: templates.why_human_review,
    Intent.IMPROVEMENT_SUGGESTIONS: templates.improvement_suggestions,
    Intent.RISK_ANALYSIS: templates.risk_analysis,
    Intent.LOAN_POLICY_CHECK: templates.loan_policy_check,
    Intent.SUMMARIZE_DECISION: templates.summarize_decision,
    Intent.UNKNOWN: templates.unknown,
}


class ResponseBuilder:
    """Builds the final natural-language response text for a turn.

    Args:
        llm: Optional future LLM provider. Always ``None`` today -- no
            concrete :class:`LLMInterface` implementation exists yet (see
            ``interfaces.py``). When one is provided, template output is
            used as grounding context passed to
            ``llm.answer_question()`` rather than returned directly,
            without any change to ``templates.py`` or the tools.
    """

    def __init__(self, llm: LLMInterface | None = None) -> None:
        self._llm = llm

    def build(
        self, intent: Intent, tool_results: dict[str, ToolResult], question: str
    ) -> str:
        """Build the response text for one turn.

        Args:
            intent: The detected intent.
            tool_results: Tool outputs gathered by the
                :class:`~loan_ai.assistant.tool_router.ToolRouter`.
            question: The original user question (forwarded to the LLM path only).

        Returns:
            The response text.
        """
        template_fn = _TEMPLATES.get(intent, templates.unknown)
        text = template_fn(tool_results)

        if self._llm is not None:
            context: dict[str, Any] = {
                "intent": intent.value,
                "template_answer": text,
                "tool_results": {name: result.data for name, result in tool_results.items()},
            }
            return self._llm.answer_question(question, context)
        return text
