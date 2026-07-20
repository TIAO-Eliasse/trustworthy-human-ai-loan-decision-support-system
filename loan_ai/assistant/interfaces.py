"""Abstract contracts for the assistant: ``Tool`` (Step 2) and ``LLMInterface`` (Step 5).

Both are deliberately abstract. ``Tool`` gives every internal capability
(prediction, explainability, counterfactual, ...) the same shape, so the
``ToolRouter`` can dispatch to any of them uniformly, and so a future
function-calling LLM can be handed the exact same ``name``/``description``
contract as a callable tool schema. ``LLMInterface`` defines what a future
LLM provider must implement -- **no method bodies are provided here**, per
the project's explicit instruction: this module only defines the seam, it
never implements it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolResult:
    """Uniform result envelope returned by every :class:`Tool`.

    Args:
        tool_name: The tool that produced this result.
        success: Whether the tool ran without error.
        data: Structured, JSON-serializable output (never free text) --
            the response builder and, later, an LLM's function-calling
            layer both consume this, not prose.
        error: Human-readable error message, set only when ``success`` is False.
    """

    tool_name: str
    success: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class Tool(ABC):
    """Base class for every internal tool the assistant can invoke.

    Each concrete tool (see ``tools.py``) wraps exactly one existing,
    already-tested capability from Modules 3-6 -- a tool never reimplements
    prediction, calibration, or explanation logic itself.
    """

    name: str
    description: str

    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult:
        """Execute the tool and return a :class:`ToolResult`."""
        raise NotImplementedError


class LLMInterface(ABC):
    """Abstract contract for a future natural-language generation provider.

    Deliberately unimplemented: this defines *what* a provider must be able
    to do, not *how*. A provider only ever receives already-computed,
    structured data (predictions, SHAP contributions, trust scores, ...)
    from the deterministic pipeline -- it is never given raw applicant data
    to reason over on its own, and it never returns a decision, only text.
    Concrete providers (``GeminiProvider``, ``OpenAIProvider``,
    ``ClaudeProvider``, ``OllamaProvider``, ...) will subclass this later;
    until then, no part of this package depends on any implementation of it.
    """

    @abstractmethod
    def generate_response(self, prompt: str, context: dict[str, Any]) -> str:
        """Generate free-form natural-language text from a prompt + structured context."""
        raise NotImplementedError

    @abstractmethod
    def summarize(self, data: dict[str, Any]) -> str:
        """Summarize structured decision data into a short natural-language paragraph."""
        raise NotImplementedError

    @abstractmethod
    def explain_prediction(self, explanation_data: dict[str, Any]) -> str:
        """Turn a structured local explanation (SHAP contributions, etc.) into prose."""
        raise NotImplementedError

    @abstractmethod
    def answer_question(self, question: str, context: dict[str, Any]) -> str:
        """Answer a free-form user question given structured decision context."""
        raise NotImplementedError
