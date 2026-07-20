"""Tool Router: dispatches a detected :class:`Intent` to the tool(s) it needs.

The mapping from intent to tools is the only place that knows which tool(s)
answer which kind of question -- everything upstream (intent detection) and
downstream (response building) is agnostic to it.
"""

from __future__ import annotations

from typing import Any

from loan_ai.assistant.intent_detector import Intent
from loan_ai.assistant.interfaces import Tool, ToolResult

# Which tools' results are needed to answer each intent. WhatIfTool is
# deliberately absent here -- it is never triggered by a free-text question,
# only invoked directly (e.g. from a dashboard "what-if" panel) via
# ToolRouter.run_tool, since it requires an explicit `overrides` dict a
# question alone doesn't carry.
INTENT_TOOLS: dict[Intent, list[str]] = {
    Intent.WHY_REJECTED: ["prediction", "explainability", "counterfactual"],
    Intent.WHY_APPROVED: ["prediction", "explainability"],
    Intent.TOP_FEATURES: ["explainability"],
    Intent.CONFIDENCE_SCORE: ["prediction"],
    Intent.UNCERTAINTY_SCORE: ["risk_analysis"],
    Intent.TRUST_SCORE: ["trust_score"],
    Intent.WHY_HUMAN_REVIEW: ["human_routing"],
    Intent.IMPROVEMENT_SUGGESTIONS: ["counterfactual"],
    Intent.RISK_ANALYSIS: ["risk_analysis"],
    Intent.LOAN_POLICY_CHECK: ["loan_policy"],
    Intent.SUMMARIZE_DECISION: ["prediction", "explainability", "trust_score", "human_routing"],
    Intent.UNKNOWN: [],
}


class ToolRouter:
    """Dispatches intents (or explicit tool names) to registered :class:`Tool` instances."""

    def __init__(self, tools: dict[str, Tool]) -> None:
        self._tools = tools

    def dispatch(
        self, intent: Intent, raw_applicant: dict[str, Any], **extra: Any
    ) -> dict[str, ToolResult]:
        """Run every tool mapped to ``intent`` and collect their results.

        Args:
            intent: The detected intent.
            raw_applicant: The active applicant's raw fields.
            **extra: Forwarded to every tool's ``run()`` (e.g. ``overrides`` for What-If).

        Returns:
            Dict of tool name -> :class:`ToolResult`, for every tool mapped to ``intent``.
        """
        return {
            name: tool.run(raw_applicant=raw_applicant, **extra)
            for name in INTENT_TOOLS.get(intent, [])
            if (tool := self._tools.get(name)) is not None
        }

    def run_tool(self, name: str, raw_applicant: dict[str, Any], **extra: Any) -> ToolResult:
        """Directly invoke a named tool, bypassing intent mapping (e.g. the What-If panel)."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(tool_name=name, success=False, error=f"Unknown tool: {name}")
        return tool.run(raw_applicant=raw_applicant, **extra)
