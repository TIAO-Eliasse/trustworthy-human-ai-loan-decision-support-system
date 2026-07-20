# Module 7 — AI Decision Assistant: Architecture

## Objective

An LLM-agnostic AI Copilot that helps loan officers understand, validate, and interact
with the AI system built in Modules 3–6. No external LLM is used or required — every
response today is generated deterministically from templates over real, computed
structured data. The architecture is designed so a future LLM provider can be plugged in
by implementing one abstract interface, without any other file changing.

## Component diagram

```
User (loan officer)
      │
      ▼
┌─────────────────────┐
│  AIDecisionAssistant │  <- single public facade (assistant.py)
└─────────┬────────────┘
          │ .ask(session_id, message, raw_applicant)
          ▼
┌─────────────────────┐
│ ConversationManager  │  conversation.py
│  - resolves active   │
│    applicant (memory)│
│  - orchestrates the  │
│    turn, records it  │
└──────┬───────┬────────┘
       │       │
       ▼       ▼
┌────────────┐ ┌─────────────────┐
│IntentDetector│ │ConversationMemory│  memory.py: per-session
│(intent_      │ │  (memory.py)     │  history + active applicant
│ detector.py) │ └─────────────────┘
└──────┬───────┘
       │ Intent
       ▼
┌─────────────────┐
│   ToolRouter     │  tool_router.py: intent -> which tool(s)
└──────┬───────────┘
       │ dispatch
       ▼
┌───────────────────────────────────────────────────────────┐
│                          Tools (tools.py)                   │
│ PredictionTool        -> Module 3 (calibrated model)         │
│ ExplainabilityTool     -> Module 6 (SHAP local explanation)   │
│ CounterfactualTool     -> Module 6 (minimal-change recourse)  │
│ WhatIfTool             -> Module 6 (hypothetical simulation)  │
│ RiskAnalysisTool       -> Module 4 (uncertainty measures)     │
│ TrustScoreTool         -> Module 6 (trust score)               │
│ HumanRoutingTool       -> Module 5 (cost + business rules)     │
│ LoanPolicyTool         -> business_rules.py (bank policies)    │
└──────────────────────────┬───────────────────────────────────┘
                            │ ToolResult (structured data only)
                            ▼
                  ┌─────────────────────┐
                  │   ResponseBuilder    │  response_builder.py
                  │  picks a template    │
                  │  (templates.py)      │
                  │  -- OR, if an LLM is │
                  │  configured, asks it │
                  │  to phrase the same  │
                  │  structured data     │
                  └──────────┬────────────┘
                             │
                             ▼
                     Natural-language response
```

## Why the assistant should initially work without an LLM

An LLM introduces non-determinism and hallucination risk — unacceptable for a system that
must justify credit decisions in an auditable way. Building a fully deterministic
assistant first (templates over real Module 3–6 output) gives a **verifiable baseline**:
every response traces back to a computed number, never a generated one. It also decouples
the assistant's and dashboard's development/testing from any LLM API's availability,
cost, or latency. When an LLM is added later, it can only ever make the already-correct
answers read more naturally — it can never make the system less correct than it already is.

## Why a decoupled architecture

Each component has one responsibility and a stable interface:

- **User Interface** (future: the Streamlit dashboard) talks only to `AIDecisionAssistant`.
- **Conversation Manager** orchestrates a turn; knows nothing about *how* intent is
  detected or *how* text is generated.
- **Intent Detection** is the component most likely to be replaced by an LLM later
  (natural language understanding is exactly what LLMs are good at) — kept small and
  isolated for exactly that reason.
- **Tool Router** only knows the intent → tool-name mapping, not what each tool does internally.
- **Tools** each wrap exactly one already-tested Module 3–6 capability — no tool
  reimplements prediction, calibration, or explanation logic.
- **Response Builder** is the only component that knows about `LLMInterface` — everything
  upstream of it is unaffected by whether an LLM is configured.

This is Dependency Inversion in practice: the system depends on abstractions
(`Tool`, `LLMInterface`), never on concrete implementations, so any one layer can be
replaced (a smarter intent classifier, a real LLM provider, a persistent memory store)
without touching the others.

## Why the LLM must only generate language, never decide

`LLMInterface` methods never receive raw applicant data and never return a decision —
they receive **already-computed structured data** (a `ToolResult.data` dict: a
prediction, SHAP contributions, a trust score, ...) and return text. The prediction,
probability, confidence, uncertainty, routing decision, and policy compliance are always
computed by the deterministic pipeline (Modules 3–6), before any LLM is ever involved.
This is a safety property, not a convenience: an LLM that could hallucinate a probability
or invent a rejection reason would be a real regulatory and trust risk in a credit system.

## How a future LLM provider integrates without changing existing code

1. Implement `interfaces.LLMInterface` (`generate_response`, `summarize`,
   `explain_prediction`, `answer_question`) in a new file, e.g. `providers/gemini.py`
   with a `GeminiProvider(LLMInterface)` class.
2. Pass an instance to `AIDecisionAssistant.from_config(config, llm=GeminiProvider(api_key=...))`.
3. Nothing else changes. `ResponseBuilder` already has the seam
   (`if self._llm is not None: return self._llm.answer_question(...)`); `ConversationManager`,
   `ToolRouter`, every `Tool`, and `templates.py` are completely unaware an LLM exists.

This is the Strategy pattern: the natural-language generation strategy is swappable
behind a fixed interface, decided at construction time via dependency injection.

## Software design principles applied

- **Single Responsibility** — one file, one job (see the file list below).
- **Dependency Inversion** — depend on `Tool`/`LLMInterface` abstractions, not concretions.
- **Open/Closed** — open to extension (new tools, new LLM providers, new bank policies via
  config), closed to modification of the orchestration core.
- **Explicit interfaces** — every `Tool` exposes `name`/`description`/`run()`, exactly the
  shape a future function-calling LLM will consume as a callable tool schema; this
  module's tool layer is not throwaway scaffolding, it is the direct foundation of that
  future integration.
- **No duplicated business logic** — every tool delegates to Module 3–6 code that is
  already implemented and unit-tested; the assistant adds orchestration, not new decision logic.

## File responsibilities (`loan_ai/assistant/`)

| File | Responsibility |
|---|---|
| `interfaces.py` | Abstract `Tool` and `LLMInterface` contracts |
| `memory.py` | Per-session conversation history + active applicant |
| `business_rules.py` | Configurable bank policy rules (distinct from Module 5's cost-based routing rules) |
| `tools.py` | The 8 concrete tools, each wrapping one Module 3–6 capability |
| `intent_detector.py` | Rule-based question → `Intent` classification |
| `tool_router.py` | `Intent` → tool dispatch |
| `templates.py` | Pure template functions, structured data in, text out |
| `response_builder.py` | Picks a template (or, later, delegates to an LLM) |
| `conversation.py` | Orchestrates one turn end to end |
| `assistant.py` | `AIDecisionAssistant` — the single public facade |

One deliberate deviation from a flat file list: `tools.py` is a separate file from
`tool_router.py` (not mentioned as its own file in the original module outline) — keeping
"define the tools" and "route to the tools" as two distinct responsibilities, consistent
with the rest of this document's Single Responsibility argument.
