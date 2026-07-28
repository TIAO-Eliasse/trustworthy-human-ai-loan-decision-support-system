[← Back to README](../../README.md)

## Module 7 — AI Decision Assistant

An LLM-agnostic AI Copilot for loan officers, built entirely on Modules 3–6 — **no
external LLM is integrated yet, on purpose** (see below). Every response today comes from
templates over real, computed structured data; the architecture is designed so a future
LLM provider (Gemini, OpenAI, Claude, a local Ollama model, ...) can be plugged in later
by implementing one abstract interface, without any other file changing.

### Run it

```bash
python scripts/generate_assistant_docs.py
```

Generates `docs/conversation_examples.md` from real runs of the assistant against real
test-set applicants. There is no long-running server yet — the dashboard (Module 8) will
be the interactive entry point; for now the assistant is used programmatically:

```python
from loan_ai.utils.config import load_assistant_config
from loan_ai.assistant.assistant import AIDecisionAssistant

config = load_assistant_config("configs/assistant_config.yaml")
assistant = AIDecisionAssistant.from_config(config)
response = assistant.ask("session-1", "Why was this application rejected?", raw_applicant=applicant)
print(response.text)
```

### Why no LLM yet

An LLM introduces non-determinism and hallucination risk — unacceptable for a system that
must justify credit decisions in an auditable way. Building a fully deterministic
assistant first (templates over real Module 3–6 output) gives a verifiable baseline: every
response traces back to a computed number, never a generated one. It also lets the
pipeline and dashboard be finished and stabilized independently of any LLM API's
availability, cost, or latency — per the explicit instruction: LLM integration happens
only after the dashboard is fully operational.

### Architecture

```
AIDecisionAssistant (facade)
  -> ConversationManager (orchestrates one turn, uses ConversationMemory for
     per-session history + the active applicant)
       -> IntentDetector (rule-based question -> Intent)
       -> ToolRouter (Intent -> which tool(s) to call)
            -> 8 Tools, each wrapping exactly one Module 3-6 capability
       -> ResponseBuilder (Intent -> templates.py function; OR, if an
          LLMInterface is configured, hands it the same structured
          tool_results as grounding context instead)
```

Full component diagram and rationale: [`docs/assistant_architecture.md`](docs/assistant_architecture.md).

### The 8 tools (`loan_ai/assistant/tools.py`)

| Tool | Wraps |
|---|---|
| `PredictionTool` | Module 3's calibrated model |
| `ExplainabilityTool` | Module 6's local SHAP explanation |
| `CounterfactualTool` | Module 6's minimal-change recourse search |
| `WhatIfTool` | Module 6's what-if simulator (direct invocation only, not question-triggered) |
| `LoanPolicyTool` | New bank-policy engine (`business_rules.py`) |
| `RiskAnalysisTool` | Module 4's uncertainty measures |
| `TrustScoreTool` | Module 6's composite trust score |
| `HumanRoutingTool` | Module 5's expected-cost + business-rule routing decision |

Every tool subclasses `interfaces.Tool` (`name`, `description`, `run() -> ToolResult`) —
no tool reimplements prediction, calibration, or explanation logic; each is a thin adapter
over already-tested code. Full interface reference:
[`docs/tool_interfaces.md`](docs/tool_interfaces.md).

### Bank policies vs. Module 5's business rules

`business_rules.py` is a **new**, distinct layer from Module 5's cost-based routing
rules: configurable, human-readable compliance checks over an applicant's *raw* fields
(income in rupees, a loan-to-income ratio cap), the language an actual bank policy
document would use — not the model's internal scaled feature space, and never a factor in
the model's own decision. Four default policies ship in
[`configs/assistant_config.yaml`](configs/assistant_config.yaml) (minimum income, minimum
loan term, maximum loan-to-income ratio, minimum collateral coverage), each with a
`metric` drawn from a fixed, named vocabulary (`business_rules.METRIC_FUNCTIONS`) rather
than an arbitrary expression, so policy configuration can't execute arbitrary code.

### Question processing and response generation

Intent detection (`intent_detector.py`) is deliberately simple keyword/regex matching,
not a classifier — the component most likely to be replaced or augmented by an LLM later,
kept small and isolated for exactly that reason. It answers every example question from
the spec (why rejected/approved, top features, confidence/uncertainty/trust score, why
sent to a human, what could improve, summarize) plus risk-analysis and loan-policy
questions. Responses are built by `templates.py` (pure `dict[str, ToolResult] -> str`
functions) — every sentence traces to a number a tool actually computed, including
graceful handling of a mismatched question (e.g. asking "why rejected" about an approved
applicant states the actual outcome rather than fabricating a rejection reason). Full
mapping and design notes: [`docs/response_templates.md`](docs/response_templates.md).

### The LLM interface (defined, not implemented)

```python
class LLMInterface(ABC):
    @abstractmethod
    def generate_response(self, prompt: str, context: dict) -> str: ...
    @abstractmethod
    def summarize(self, data: dict) -> str: ...
    @abstractmethod
    def explain_prediction(self, explanation_data: dict) -> str: ...
    @abstractmethod
    def answer_question(self, question: str, context: dict) -> str: ...
```

No method body, no concrete provider (`GeminiProvider`, `OpenAIProvider`, ...) — exactly
as instructed. `ResponseBuilder` and `AIDecisionAssistant` already accept an optional
`llm: LLMInterface | None` (always `None` today); an LLM only ever receives
already-computed structured data as grounding context, never raw applicant data to reason
over on its own, and it returns text, never a decision.

### Result on the real dataset

`docs/conversation_examples.md` is generated by `scripts/generate_assistant_docs.py`
against three real Stage B test-set applicants (confidently approved, confidently
rejected, borderline) — real system output, not a hand-written illustration. Sample (a
real rejected applicant, P(Rejected) = 76.0%):

> **Q:** Why was this application rejected?
>
> **A:** The application was rejected (P(Rejected) = 76.0%). The main risk factors were
> asset-to-loan ratio, debt service ratio, commercial assets value, loan term, and loan
> amount. The clearest path to approval is to decrease **loan amount** by roughly 16%,
> which would raise the approval probability to 56.7%.

### Configuration

[`configs/assistant_config.yaml`](configs/assistant_config.yaml) references the existing
Module 6 (`xai_config_path`) and Module 5 (`human_ai_config_path`) configs rather than
duplicating model/pipeline paths — the assistant is an orchestration layer, never a second
source of truth for artifact locations — plus the bank policy list and a memory turn
limit. As with Modules 5/6, the Pydantic schema (`AssistantConfig`) lives in
`loan_ai/utils/config.py`, no separate `assistant/config.py`.

### Tests

75 unit tests (`tests/unit/assistant/`), built against the same small synthetic
`LoanExplainer` pattern as Module 6's tests (never the real dataset): ABC enforcement for
`Tool`/`LLMInterface`, conversation memory (session isolation, turn trimming), the bank
policy engine (unknown-metric rejection, min/max operators, ratio computation), intent
detection for every example question, all 8 tools (including graceful failure on bad
input), tool routing, every response template (including the missing-data and
prediction-mismatch fallbacks), the response builder's template-vs-LLM seam (using a
stub `LLMInterface` implementation), conversation orchestration (no-applicant prompt,
applicant persistence across turns, history recording), and the assistant facade's `ask`/
`what_if` wiring. A real-artifact integration smoke test (not part of the automated suite)
against the actual Stage B model caught and fixed one real bug during development: the
risk-band helper had inverted polarity (labeling high uncertainty "very low" risk).

