[← Back to README](../../README.md)

## Module 8 — Interactive Dashboard

A production-quality, 9-page Streamlit dashboard integrating every module built so far.
It is a **pure presentation layer**: no prediction, calibration, uncertainty, routing, or
explanation logic lives here — every number traces back to an already-validated Module
1–7 computation.

### Run it

```bash
streamlit run loan_ai/dashboard/app.py
```

Requires Modules 1, 3, 5, and 6 to have already been run at least once (see
[`docs/deployment_guide.md`](docs/deployment_guide.md) for the exact command sequence).
Opens at `http://localhost:8501`.

### The 6 pages

Only end-user-facing pages are wired into the app: a loan officer working individual
cases does not need visibility into model governance metrics or system configuration, so
Model Performance, Administration, and About pages were deliberately left out of this
build (that information still exists as computed reports and in this documentation).

| Page | Shows |
|---|---|
| Home | Short app introduction plus a directory of the other pages |
| Loan Prediction | Applicant intake form -> prediction, probabilities, confidence/trust/uncertainty gauges, routing decision |
| Decision Explanation | SHAP waterfall, force plot, feature contributions, counterfactual recommendation, What-If simulator, natural-language explanation |
| Uncertainty Analysis | Applicant-level gauges + entropy/tree-disagreement, plus population-level risk-coverage, histograms, coverage-vs-accuracy |
| Human Review | This session's live escalated-case queue (built from Loan Prediction submissions, not a test-set sample); reviewers can Approve/Reject/Request more information (persisted to `reports/human_review_decisions.csv`) |
| AI Assistant | A chat interface over Module 7's `AIDecisionAssistant` -- still no external LLM |

Full per-page walkthrough: [`docs/dashboard_user_guide.md`](docs/dashboard_user_guide.md).

### Architecture

```
app.py (entry point: page config, session init, CSS, logging)
  -> navigation.py (st.navigation + explicit st.Page(callable, url_path=...))
       -> pages/*.py (one render() function each)
            -> components/{cards,charts,forms,gauges,tables,sidebar}.py (reusable, pure)
            -> utils.py (the ONLY file that loads a config/report or calls Module 3-7 code;
               every function is st.cache_resource or st.cache_data)
            -> state.py (typed st.session_state accessors)
```

A single shared concept anchors the whole app: the **active applicant**
(`state.get_active_applicant()`), set on Loan Prediction or Human Review and read by
Decision Explanation, Uncertainty Analysis, and AI Assistant -- all three always describe
the same applicant, computed once per session via a cached `explain_applicant()`. Loan
Prediction and AI Assistant both reach Module 5's routing decision through the exact same
`AIDecisionAssistant.tool_router`, so they can never disagree. Full component diagram and
the module-by-module backend communication table:
[`docs/dashboard_architecture.md`](docs/dashboard_architecture.md).

### Caching and performance

`st.cache_resource` for configs and the single shared `AIDecisionAssistant` (built once
per server process; conversation-history isolation between users is handled inside the
assistant itself via session id, not by rebuilding it per session). `st.cache_data` for
every report file and every per-applicant computation (SHAP explanation, counterfactual
search), keyed by the applicant's value so the same applicant is never explained twice.
Expensive user inputs (the intake form, the What-If sliders) are wrapped in `st.form` so
dragging a slider never triggers the pipeline until the user explicitly submits.

### Testing

22 tests (`tests/unit/dashboard/`): 9 end-to-end page tests using
`streamlit.testing.v1.AppTest` (headless, no browser) against the **real** Stage B
artifacts on disk -- covering every one of the 6 pages both with and without an active
applicant, a real form submission producing a decision, a real AI Assistant chat
exchange, and the full `app.py` entry point through `st.navigation`; plus pure unit tests
for the theme system, applicant validation, and the Plotly chart builders. One real bug
was caught and fixed during this testing: every page shares the function name `render`,
which made `st.navigation` infer a colliding URL pathname for every page until an
explicit `url_path` was added to each `st.Page(...)` call. Full conventions (including
the self-contained-script requirement for `AppTest.from_function`) in
[`docs/developer_guide.md`](docs/developer_guide.md).

### Documentation

[`docs/dashboard_architecture.md`](docs/dashboard_architecture.md),
[`docs/dashboard_user_guide.md`](docs/dashboard_user_guide.md),
[`docs/deployment_guide.md`](docs/deployment_guide.md),
[`docs/developer_guide.md`](docs/developer_guide.md).
