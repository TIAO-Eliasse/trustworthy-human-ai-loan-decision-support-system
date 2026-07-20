from __future__ import annotations

from typing import Any

from loan_ai.assistant.intent_detector import Intent
from loan_ai.assistant.interfaces import Tool, ToolResult
from loan_ai.assistant.tool_router import INTENT_TOOLS, ToolRouter


class _StubTool(Tool):
    def __init__(self, name: str) -> None:
        self.name = name
        self.description = f"stub {name}"
        self.calls: list[dict[str, Any]] = []

    def run(self, **kwargs: Any) -> ToolResult:
        self.calls.append(kwargs)
        return ToolResult(tool_name=self.name, success=True, data={"called_with": kwargs})


def test_dispatch_calls_every_tool_mapped_to_the_intent() -> None:
    tools = {name: _StubTool(name) for name in {"prediction", "explainability", "counterfactual"}}
    router = ToolRouter(tools)

    results = router.dispatch(Intent.WHY_REJECTED, raw_applicant={"income_annum": 1})

    assert set(results.keys()) == set(INTENT_TOOLS[Intent.WHY_REJECTED])
    assert all(r.success for r in results.values())


def test_dispatch_skips_tools_not_registered() -> None:
    router = ToolRouter({"prediction": _StubTool("prediction")})

    results = router.dispatch(Intent.WHY_REJECTED, raw_applicant={})

    # explainability/counterfactual are mapped but not registered -- silently skipped.
    assert set(results.keys()) == {"prediction"}


def test_dispatch_unknown_intent_returns_no_tools() -> None:
    router = ToolRouter({"prediction": _StubTool("prediction")})

    results = router.dispatch(Intent.UNKNOWN, raw_applicant={})

    assert results == {}


def test_run_tool_forwards_extra_kwargs() -> None:
    stub = _StubTool("what_if")
    router = ToolRouter({"what_if": stub})

    router.run_tool("what_if", raw_applicant={"a": 1}, overrides={"income_annum": 2})

    assert stub.calls[0]["overrides"] == {"income_annum": 2}


def test_run_tool_unknown_name_returns_failed_result() -> None:
    router = ToolRouter({})

    result = router.run_tool("does_not_exist", raw_applicant={})

    assert result.success is False
    assert "does_not_exist" in result.error
