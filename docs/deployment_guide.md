# Module 8 — Deployment Guide

## Prerequisites

- Python 3.10+
- The repository's `.venv` with `pip install -r requirements.txt` (includes `streamlit`, `shap`, `plotly`)

## Step 1 — Generate every upstream artifact

The dashboard is a pure presentation layer: it reads files produced by Modules 1–7. Run
them once, in order, before starting the dashboard for the first time (or after any model
retraining):

```bash
python scripts/run_data_engineering.py --config configs/data_engineering_no_cibil_extended.yaml
python scripts/run_model_training.py   --config configs/model_training_no_cibil_extended.yaml
python scripts/run_calibration.py      --config configs/calibration_no_cibil_extended.yaml
python scripts/run_uncertainty.py      --config configs/uncertainty_no_cibil_extended.yaml
python scripts/run_human_ai.py         --config configs/human_ai_no_cibil_extended.yaml
python scripts/run_xai.py              --config configs/xai_no_cibil_extended.yaml
```

Each command's output is documented in the corresponding module's README section. The
dashboard's `configs/dashboard_config.yaml` references
`configs/{model_training,calibration,uncertainty}_no_cibil_extended.yaml` and
`configs/assistant_config.yaml` (which itself references the XAI and Human-AI configs) —
if any of those paths change, update `configs/dashboard_config.yaml` accordingly.

## Step 2 — Run the dashboard locally

```bash
streamlit run loan_ai/dashboard/app.py
```

Opens at `http://localhost:8501`. First load takes longer (building the
`AIDecisionAssistant` — fitting the SHAP explainer wrapper, etc., cached via
`st.cache_resource` for the rest of the process's life).

### Useful flags

```bash
streamlit run loan_ai/dashboard/app.py --server.port 8080
streamlit run loan_ai/dashboard/app.py --server.headless true   # no auto-open browser, for servers
```

## Step 3 (optional) — Persistent logs and reviewer decisions

`app.py` configures file logging to `logs/dashboard.log` (created on first run) and the
Human Review page appends to `reports/human_review_decisions.csv`. Both are plain files —
back them up or mount them on persistent storage if deploying to an ephemeral container.

## Running on a remote server / container

1. Ensure the container includes the full repository (code + `configs/` + `data/` +
   `artifacts/` + `reports/` — the dashboard needs the already-generated artifacts from
   Step 1, not just the source code).
2. `pip install -r requirements.txt`.
3. `streamlit run loan_ai/dashboard/app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`.
4. No environment variables or API keys are required for this version (no external LLM
   is integrated yet — see `docs/assistant_architecture.md`).

## Resource notes

- The Random Forest (300 trees) and SHAP `TreeExplainer` are loaded once into memory per
  server process (`st.cache_resource`) — expect a single dashboard process to hold this
  in RAM for its lifetime; horizontal scaling (multiple processes) each pays this cost once.
  Session isolation is intentionally per-session-id inside `AIDecisionAssistant`, not
  per-process, so multiple browser tabs/users share one model instance safely.
- The Human Review page loads the full test set's routing results and reconstructed raw
  applicants (~641 rows) once per process, cached.

## Verifying a deployment

```bash
python -m pytest tests/unit/dashboard -q
```

Runs the full `streamlit.testing.v1.AppTest`-based suite headlessly (no browser needed) —
confirms every page renders without exception against the real artifacts on disk, which
is also a good post-deployment smoke check if run against the deployed environment's data.
