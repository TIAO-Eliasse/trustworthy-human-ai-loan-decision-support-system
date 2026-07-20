# Module 8 — Dashboard Architecture

## Objective

A production-quality Streamlit dashboard integrating every module built so far (1–7)
into a single, coherent banking-style interface. The dashboard is a **pure presentation
layer**: it introduces no new prediction, calibration, uncertainty, routing, or
explanation logic. Every number displayed traces back to an already-validated Module 1–7
computation.

## Component diagram

```
streamlit run loan_ai/dashboard/app.py
      |
      v
app.py            -- st.set_page_config, session-state init, CSS injection, logging
      |
      v
navigation.py      -- st.navigation([st.Page(page.render, ...) for page in 6 pages])
      |
      v
   pages/*.py       -- one render() function per page (Home, Loan Prediction,
                        Decision Explanation, Uncertainty Analysis, Human Review,
                        AI Assistant)
      |
      v
components/*.py     -- cards, charts, gauges, forms, tables, sidebar (shared, reusable)
      |
      v
utils.py             -- the ONLY place that loads configs/reports or calls Module 3-7
                         code, every function wrapped in st.cache_resource/st.cache_data
      |
      v
state.py               -- st.session_state: active applicant, prediction history,
                           reviewer decisions, chat transcript, theme, session id
```

## Page navigation

`navigation.py` uses the modern `st.navigation()`/`st.Page()` API with explicit Python
callables and explicit `url_path` values — **not** Streamlit's legacy filename-based
`pages/` auto-discovery (which would have silently activated too, since
`loan_ai/dashboard/pages/` is a sibling directory of `app.py`, and would have conflicted
with the explicit navigation). Every page function shares the name `render`, so an
explicit `url_path` is required per page to avoid a routing collision (`app.py` failed
its first startup with exactly this error during development — see Testing below).

## Why each page exists

| Page | Purpose |
|---|---|
| Home | App introduction plus a brief directory of the other pages. Never a single case. |
| Loan Prediction | Entry point for a new applicant — captures raw fields, runs the full decision pipeline once. |
| Decision Explanation | Answers "why" for the active applicant (Module 6: SHAP, counterfactual, what-if). |
| Uncertainty Analysis | Answers "how much to trust this" — applicant gauges + population-level diagnostics (Module 4/6). |
| Human Review | This session's live reviewer queue for Module 5's escalated decisions, with a recordable decision. |
| AI Assistant | Conversational Q&A over the active applicant (Module 7, no LLM). |

Model governance (accuracy/ROC-AUC/calibration curves) and administration (config/threshold
inspection, logs) pages were deliberately left out of this build: the intended user is a
loan officer working individual cases, who does not need model-internals or system-config
visibility. That information still exists as already-computed reports under `reports/` and
remains fully documented in the module writeups (`docs/architecture.md`,
`docs/xai_report.md`, etc.) for anyone auditing the system.

## Information flow between pages

A single shared concept anchors the whole app: the **active applicant**
(`state.get_active_applicant()` / `state.set_active_applicant()`). It is set on **Loan
Prediction** (a new form submission) or **Human Review** (selecting a queued case), and
read by **Decision Explanation**, **Uncertainty Analysis**, and **AI Assistant** — all
three always describe the same applicant, computed exactly once per distinct applicant
per session via `utils.explain_applicant` (`st.cache_data`-memoized). `prediction_history`
accumulates every prediction made in the session (Loan Prediction page) with the full
routing detail (confidence, uncertainty, expected cost, triggered rules) already attached
— **Human Review** derives its queue by filtering this same list for
`decision_state in {"Human Review", "Senior Expert Review"}`, so it is never a second,
disconnected source of applicants; a case only ever reaches the queue because Loan
Prediction actually routed it there. `reviewer_decisions` persists human-review outcomes
both in session state and to `reports/human_review_decisions.csv` (durable across app
restarts). Nothing is computed twice with different logic across pages — e.g. Loan
Prediction and AI Assistant both reach the same `HumanRoutingTool` through
`AIDecisionAssistant.tool_router`, so they can never disagree.

## How the dashboard communicates with every backend module

| Module | Dashboard access point |
|---|---|
| 4 (Uncertainty) | `utils.get_uncertainty_scores()`, `utils.get_uncertainty_config()` — per-sample profile, risk-coverage |
| 5 (Human-AI Collaboration) | Live `HumanRoutingTool` calls via the assistant's `tool_router`, on every Loan Prediction submission |
| 6 (Explainable AI) | `utils.explain_applicant()`, `utils.get_counterfactual()`, `utils.run_what_if()` — direct `LoanExplainer` calls |
| 7 (AI Decision Assistant) | `utils.get_assistant()` — the single cached `AIDecisionAssistant`, used by both Loan Prediction (tools) and AI Assistant (chat) |

No page ever re-trains, re-calibrates, or re-fits anything — every heavy computation was
already performed by `scripts/run_*.py` and is either loaded from a report file or
computed once from the already-fitted `LoanExplainer`/`AIDecisionAssistant`.

## Caching strategy

- `st.cache_resource`: configs (immutable Pydantic objects) and the `AIDecisionAssistant`
  (built once per server process; conversation-history isolation between browser
  sessions is handled inside `AIDecisionAssistant` itself via the session id, not by
  rebuilding the assistant per session).
- `st.cache_data`: report JSON/CSV files, the reconstructed raw test set, and per-applicant
  computations (`explain_applicant`, `get_counterfactual`, `get_explainer_outputs`) —
  keyed by the applicant dict's value, so the same applicant is never explained twice.
- Deliberately **not** cached: `run_what_if` (a single cheap model call, and overrides are
  by definition different every time the user changes a slider) and reviewer-decision writes.

## Session state (`state.py`)

| Key | Purpose |
|---|---|
| `session_id` | Stable UUID per browser session; the AI Assistant's conversation-memory key |
| `selected_applicant` | The active applicant, shared across pages |
| `prediction_history` | Every prediction made this session (Loan Prediction page) |
| `reviewer_decisions` | Human Review outcomes, also persisted to CSV |
| `chat_transcript` | Displayed chat history (mirrors the assistant's own internal memory) |
| `theme_mode` | `"light"`/`"dark"` — drives both custom CSS and the Plotly template |

## Software design notes

- **Single Responsibility**: `theme.py` never loads data, `utils.py` never renders
  widgets, `state.py` never calls a Module 3–7 function directly.
- **No duplicated computation**: every page-level chart/metric is built from a function
  in `components/` or `utils.py`, never inlined ad hoc in a page module.
- **LLM-agnostic, still**: the AI Assistant page calls `AIDecisionAssistant.ask()`
  exactly as Module 7 defined it — the dashboard adds a chat UI, nothing else. No
  external LLM is integrated in this module, per explicit instruction.
