# Trustworthy Human-AI Loan Decision Support System

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-FF4B4B)
![Status](https://img.shields.io/badge/status-capstone--research-lightgrey)

A research-grade AI system for loan approval decisions: a calibrated, uncertainty-aware
Random Forest, a cost-sensitive human-AI routing policy, a SHAP-based explainability
layer, and a deployed interactive dashboard — built and verified module by module.

**[Live Demo](https://trustworthy-human-ai-loan-decision-support-system.streamlit.app/)**
·
**[Paper (PDF)](deliverables/Trustworthy_Loan_Decision_Support_Paper.pdf)**
·
**[Defense Slides (PPTX)](deliverables/Defense_Slides_7min.pptx)**
·
**[Architecture](docs/architecture.md)**

## Why this project

Most credit-scoring work stops at "which classifier is most accurate." A bank actually
needs more: a probability it can trust, a way to know when the model doesn't know, an
explicit and auditable rule for when a human should decide instead of the model, and an
explanation a reviewer — or an applicant — can act on. This project builds and verifies
all four, end to end, on a real (if near-deterministically labeled) loan-approval
dataset. Full argument and results: [the paper](deliverables/Trustworthy_Loan_Decision_Support_Paper.pdf).

## Highlights

- **A model too good to trust — verified, not assumed.** The full-feature model hits
  100% test accuracy. Confirmed genuine (not a leak) four independent ways, then
  deliberately re-evaluated on a controlled ablation with real predictive uncertainty.
- **An empirically discovered "human zone," not an assumed 0.5 threshold.** Binning raw
  predicted probability against real accuracy locates the exact interval where the model
  is unreliable; a realized-cost threshold search finds the true cost-optimal cutoff
  (0.187, not 0.5) — cutting decision cost by 66%.
- **Cost-sensitive human-AI routing that beats every naive baseline**: full accuracy on
  automated decisions, at roughly half the cost of a confidence-threshold policy.
- **A deployed system, not just a report**: a 6-page Streamlit dashboard with a live
  human-review queue and a template-grounded (zero-hallucination) AI assistant.

## Project Status

| Module | Status |
|---|---|
| 1. Data Engineering | Done |
| 2. Model Development (Random Forest) | Done |
| 3. Probability Calibration | Done |
| 4. Uncertainty Estimation | Done |
| 5. Human-AI Collaboration | Done |
| 6. Explainable AI | Done |
| 7. AI Decision Assistant | Done |
| 8. Interactive Dashboard | Done |
| 9. Responsible AI (fairness/bias audit) | Not yet built — see the paper's Ethical Statement |

> **Official model decision (2026-07-20)**: Module 5 onward builds on the **Stage B
> no-`cibil_score` model** (16 features, extended domain ratios) —
> `artifacts/calibration_no_cibil_extended/best_calibrated_model.pkl` — not the original
> `cibil_score`-included pipeline. See
> [`docs/modules/05_feature_ablation_study.md`](docs/modules/05_feature_ablation_study.md)
> and [`notebooks/05_final_model_summary.ipynb`](notebooks/05_final_model_summary.ipynb)
> for the full rationale. **Important nuance**: for this specific model, calibration
> selected the *original, uncalibrated* Random Forest as best (Platt and isotonic both
> slightly overfit the weak signal on 640 samples) — so despite the filename,
> `best_calibrated_model.pkl` here is literally the plain, uncalibrated
> `RandomForestClassifier`, not a `CalibratedClassifierCV`. This is documented, not
> hidden: it's a real finding, and downstream code that unwraps a Random Forest
> (`loan_ai.uncertainty.variance.extract_random_forest`) already handles both cases.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run loan_ai/dashboard/app.py
```

Requires Python 3.10+ and Modules 1, 3, 5, 6 to have already generated their artifacts —
see [`docs/deployment_guide.md`](docs/deployment_guide.md) for the full command
sequence, or just visit the
[live demo](https://trustworthy-human-ai-loan-decision-support-system.streamlit.app/).

## Repository Structure

```
loan_ai/                          # Installable package — all production logic
├── utils/                        # config (Pydantic+YAML), logging, seeding, exceptions, I/O
├── data/                         # loading, validation, EDA summary/figures, splitting
├── preprocessing/                # cleaning + the reusable sklearn preprocessing pipeline
├── feature_engineering/          # domain ratio features, encoding, scaling, selection
├── models/                       # Random Forest builder, hyperparameter search, trainer, predictor
├── evaluation/                   # classification metrics, repeated CV, Plotly figures
├── training/                     # Module 2 orchestration (config -> train -> evaluate -> persist)
├── calibration/                  # Platt/isotonic calibration, ECE/MCE/NLL, plots, orchestration
├── uncertainty/                  # confidence/entropy/variance measures, thresholds, selective prediction
├── human_ai/                     # cost model, business rules, decision policy, router, simulation
├── xai/                          # SHAP explainer, global/local explanations, counterfactual, what-if
├── assistant/                    # LLM-agnostic AI Copilot: tools, intent detection, templates
└── dashboard/                    # Streamlit UI: pages/, components/, theme/state/utils (Module 8)

configs/                 # YAML configuration (data_engineering.yaml, model_training.yaml, ...)
data/processed/          # Generated train/val/test splits (regenerable, not committed)
artifacts/               # Fitted pipeline, encoders, and models, saved with joblib (regenerable)
reports/                 # Validation/summary/metrics/CV JSON reports + figures (regenerable)
notebooks/               # Interactive notebooks for manual inspection/testing
scripts/                 # CLI entry points (run_data_engineering.py, run_model_training.py, ...)
tests/                   # Unit tests, mirrors loan_ai/ structure
docs/                    # Architecture, deep-dive module docs, and design decisions
deliverables/            # Final paper (PDF) and defense slides (PPTX)
```

## Documentation

Each module was built, tested, and verified before the next one was started on top of
it — the full write-up (pipeline steps, real results on this dataset, and honest
complications) lives in its own file:

| Module | What it covers |
|---|---|
| [1. Data Engineering](docs/modules/01_data_engineering.md) | Load, validate, clean, split, and the feature-engineering pipeline |
| [2. Model Development](docs/modules/02_model_development.md) | Random Forest tuning, repeated CV, and the leakage-verification story |
| [3. Probability Calibration](docs/modules/03_probability_calibration.md) | Platt vs. isotonic, ECE/MCE/NLL, before/after results |
| [4. Uncertainty Estimation](docs/modules/04_uncertainty_estimation.md) | Confidence, entropy, tree disagreement, decision thresholds |
| [5. Feature Ablation Study](docs/modules/05_feature_ablation_study.md) | What happens without `cibil_score` — the official downstream model |
| [6. Human-AI Collaboration](docs/modules/06_human_ai_collaboration.md) | Cost model, business rules, routing policy, simulation results |
| [7. Explainable AI](docs/modules/07_explainable_ai.md) | SHAP global/local explanations, counterfactuals, what-if, interactions |
| [8. AI Decision Assistant](docs/modules/08_ai_decision_assistant.md) | The LLM-agnostic conversational tool, tools, and templates |
| [9. Interactive Dashboard](docs/modules/09_interactive_dashboard.md) | The deployed Streamlit app, pages, and architecture |

Further reading: [`docs/architecture.md`](docs/architecture.md) (full system design),
[`docs/dashboard_user_guide.md`](docs/dashboard_user_guide.md),
[`docs/deployment_guide.md`](docs/deployment_guide.md),
[`docs/developer_guide.md`](docs/developer_guide.md).

## Tests

```bash
pytest tests/ -v
```

Over 280 unit tests across every module, run against small synthetic fixtures — never
the real dataset.
