# Architecture Document
## Trustworthy Human-AI Loan Decision Support System

Status: **Design phase — no implementation yet.**
Dataset observed: `Loan_approval_dataset.csv` — binary target `loan_status` (Approved/Rejected), tabular features (income, loan_amount, loan_term, cibil_score, dependents, education, self_employed, asset values). This shape (tabular, binary classification, high-stakes financial decision) drives several decisions below (e.g. boosting models + calibration + conformal prediction over deep learning).

---

## 1. Guiding Principle

This is not "train a model and plot a confusion matrix." It is a **decision-support system**: the model's raw output is one input among several (calibrated probability, uncertainty band, explanation, fairness audit) that feed a **decision policy** deciding whether the AI decides alone, or defers to a human. The architecture is built around that pipeline, not around a notebook.

Everything is **configuration-driven**: swapping a model, a calibration method, or a decision threshold should never require touching Python source, only a YAML file.

---

## 2. Top-Level Directory Structure

```
ML project/
├── loan_ai/                # Installable Python package — all production/research logic
├── configs/                 # All configuration (Hydra-composable YAML)
├── data/                     # Data storage, versioned via DVC, gitignored raw content
├── notebooks/                # Exploratory work ONLY — never imported by loan_ai
├── artifacts/                 # Serialized models, calibrators, run metadata (per experiment)
├── outputs/                    # Reports, figures, generated dashboards exports
├── tests/                       # Test suite mirroring loan_ai/ structure
├── scripts/                      # Thin CLI entry points that call loan_ai pipelines
├── docs/                          # This document + Architecture Decision Records
├── .github/workflows/               # CI: lint, type-check, test, on every PR
├── pyproject.toml
├── requirements.txt / environment.yml
├── Makefile
└── README.md
```

### Why each directory exists

| Directory | Responsibility | Why separated |
|---|---|---|
| `loan_ai/` | All importable logic: data, models, calibration, XAI, dashboard | Single source of truth; anything reusable lives here, never in a notebook or script |
| `configs/` | Declarative description of *what* to run (which model, which threshold, which data path) | Decouples experiment definition from code — enables reproducibility and non-engineers to run experiments |
| `data/` | Physical data storage (`raw/`, `interim/`, `processed/`, `external/`) | Enforces the immutability of raw data and makes each transformation stage inspectable |
| `notebooks/` | EDA, prototyping, one-off analysis | Notebooks are for humans exploring, not for logic that must be tested/reused. Nothing in `loan_ai/` should ever depend on a notebook |
| `artifacts/` | Trained models, calibration maps, conformal thresholds, run metadata (per `experiment_id`) | Keeps trained objects out of source control conceptually distinct from code; enables model registry-like lookups |
| `outputs/` | Generated reports, evaluation plots, exported dashboard snapshots | Disposable/regenerable — never a dependency of code, safe to delete and regenerate |
| `tests/` | Unit + integration tests, mirrors `loan_ai/` package layout 1:1 | Makes "where's the test for module X" trivial; enforces test coverage discipline per module |
| `scripts/` | `train.py`, `evaluate.py`, `run_dashboard.py` — argument-parsing wrappers only | CLI concerns (argparse/click, entry points) kept out of the package logic itself |
| `docs/` | Architecture doc (this file), ADRs (Architecture Decision Records) for future decisions | Long-lived rationale — "why did we choose isotonic over Platt" survives staff turnover |

---

## 3. The `loan_ai/` Package

```
loan_ai/
├── __init__.py
├── config/
│   ├── schema.py            # Pydantic models: typed, validated config objects
│   └── loader.py            # Hydra/OmegaConf composition + validation entrypoint
│
├── data/
│   ├── loaders.py           # Read raw CSV / future DB or API sources
│   ├── schema.py            # Pandera schema: column names, dtypes, allowed ranges
│   └── splitting.py         # Train/val/test split (stratified, seeded)
│
├── preprocessing/
│   ├── cleaners.py          # Missing values, type coercion, outlier handling
│   ├── encoders.py          # Categorical encoding (education, self_employed)
│   ├── scalers.py           # Numerical scaling strategies
│   └── pipeline.py          # Assembles sklearn ColumnTransformer/Pipeline from config
│
├── feature_engineering/
│   ├── ratios.py            # Domain features: debt-to-income, loan-to-asset ratio, etc.
│   ├── transformers.py      # Custom sklearn-compatible transformers (fit/transform)
│   └── selection.py         # Feature selection / importance-based pruning
│
├── models/
│   ├── base.py              # Abstract model interface (Protocol/ABC): fit/predict_proba/save/load
│   ├── sklearn_models.py    # Logistic regression, random forest wrappers
│   ├── boosting_models.py  # XGBoost / LightGBM / CatBoost wrappers
│   ├── registry.py          # Factory pattern: build model from config name
│   └── trainer.py           # Generic training loop: cross-validation, hyperparameter search
│
├── evaluation/
│   ├── metrics.py           # AUC, F1, precision/recall, KS-statistic, business cost metrics
│   ├── reports.py           # Structured evaluation report generation (JSON/HTML)
│   └── visualization.py     # ROC/PR curves, confusion matrix, calibration curve plots
│
├── calibration/
│   ├── calibrators.py       # Platt scaling, isotonic regression, temperature scaling
│   └── diagnostics.py       # Reliability diagrams, Expected Calibration Error, Brier score
│
├── uncertainty/
│   ├── conformal.py         # Conformal prediction — distribution-free coverage guarantees
│   ├── ensembles.py         # Bootstrap / bagging-based predictive uncertainty
│   └── metrics.py           # Sharpness, coverage, uncertainty-quality metrics
│
├── responsible_ai/
│   ├── fairness_metrics.py  # Demographic parity, equalized odds across sensitive groups
│   ├── bias_audit.py        # Slice-based performance audit (e.g. by education, dependents)
│   └── robustness_checks.py # Sensitivity to input perturbation, data drift checks
│
├── xai/
│   ├── global_explainers.py # SHAP summary plots, permutation importance
│   ├── local_explainers.py  # Per-instance SHAP/LIME explanations
│   └── narrative.py         # Template-based natural-language explanation of a decision
│
├── human_ai/
│   ├── decision_policy.py   # Confidence bands → auto-approve / auto-reject / defer-to-human
│   ├── feedback_loop.py     # Captures human overrides for future retraining/audit
│   └── trust_calibration.py # Tracks agreement rate between human and AI over time
│
├── decision_assistant/
│   ├── assistant.py         # Orchestrates model + calibration + uncertainty + XAI + policy into ONE decision object
│   └── policies.py          # Business-rule thresholds (regulatory floors, override rules)
│
├── pipelines/
│   ├── training_pipeline.py  # End-to-end: data → preprocessing → training → calibration → artifacts
│   └── inference_pipeline.py # End-to-end: raw input → decision object
│
├── dashboard/
│   ├── app.py                # Streamlit/Dash entry point
│   ├── pages/                 # One file per dashboard view (overview, single-applicant, fairness)
│   └── components/            # Reusable UI widgets (probability gauge, SHAP waterfall, etc.)
│
└── utils/
    ├── logging.py             # Centralized structured logging setup
    ├── io.py                  # Path handling, artifact save/load helpers
    ├── seed.py                # Global seeding utility (numpy, random, framework-specific)
    └── exceptions.py          # Custom exception hierarchy (DataValidationError, ModelNotFoundError...)
```

### Module responsibilities & interaction

- **`data` → `preprocessing` → `feature_engineering`**: strictly linear, each stage consumes the previous stage's validated output. `data.schema` enforces a contract so `preprocessing` never has to defensively re-check raw dtypes.
- **`models`** depends only on `preprocessing`/`feature_engineering` outputs (a feature matrix) — it has zero knowledge of calibration, uncertainty, or XAI. This is the key SOLID boundary: a model is "a thing that fits and predicts," nothing else.
- **`calibration`** wraps a trained model's raw output. It depends on `models.base` (the interface), not on any concrete model class.
- **`uncertainty`** operates on calibrated probabilities (or directly on model outputs for ensembles) — independent of `xai` and `human_ai`.
- **`xai`** depends on the trained model + a data sample; it does not depend on `calibration` or `uncertainty` (it explains predictions, not probabilities-with-uncertainty).
- **`responsible_ai`** depends on evaluation outputs sliced by sensitive/proxy attributes; it is a cross-cutting audit layer, not part of the online decision path.
- **`decision_assistant`** is the **composition root** for the online path: it calls the trained model, the calibrator, the uncertainty estimator, and the XAI module, and hands the bundle to `human_ai.decision_policy` to produce a final `Decision` object (label, probability, confidence interval, explanation, "defer to human" flag).
- **`dashboard`** is a pure consumer: it calls `decision_assistant` and `evaluation`/`responsible_ai` reports. It contains no business logic itself — only presentation.
- **`pipelines`** are the only modules allowed to import across many other modules — they are explicitly the orchestration layer, keeping every other module decoupled from its neighbors.

This gives a **dependency direction** (arrows point one way, no cycles):

```
data → preprocessing → feature_engineering → models → calibration → uncertainty ↘
                                                            ↓                     decision_assistant → human_ai → dashboard
                                                          xai ------------------↗
                                                  responsible_ai (cross-cutting, reads evaluation outputs)
```

---

## 4. Design Principles Applied

**Single Responsibility Principle** — every module does exactly one job (`calibration` only calibrates; it never trains or explains). Enforced by the directory-per-concern layout above.

**Open/Closed Principle** — `models.registry` and `calibration.calibrators` use a **factory/registry pattern**: adding a new model or calibration method means adding one new file + one registry entry, never editing existing code.

**Liskov Substitution** — `models.base.BaseModel` is an ABC/Protocol (`fit`, `predict_proba`, `save`, `load`). Any concrete model (logistic regression, XGBoost) is interchangeable everywhere a `BaseModel` is expected, including inside `calibration` and `decision_assistant`.

**Interface Segregation** — small, focused interfaces: a `Calibrator` protocol only needs `fit(probs, y)` / `transform(probs)`; it is not forced to implement unrelated methods.

**Dependency Inversion** — high-level modules (`pipelines`, `decision_assistant`) depend on abstractions (`BaseModel`, `Calibrator`, `UncertaintyEstimator` protocols), not concrete classes. Concrete classes are injected via `config` + `registry`, never hardcoded/imported by name in orchestration code.

**Separation of Concerns** — data/model/UI are physically separate packages (`data`, `models`, `dashboard`); the dashboard never touches a DataFrame transformation directly, only calls into `loan_ai` APIs.

**Reusability** — `feature_engineering.transformers` are sklearn-compatible (`fit`/`transform`), so they compose inside a standard `Pipeline` and are reusable in both training and inference without duplicated logic.

**Reproducibility** — see Section 8.

**Clean Code / Type Hints** — every public function is fully type-hinted; `mypy` runs in CI. Config objects are Pydantic models, not raw dicts, so malformed configs fail fast with a clear error instead of a cryptic `KeyError` three layers deep.

**Logging** — `utils.logging` provides one structured logger factory used everywhere; no `print()` calls anywhere in `loan_ai/`.

**Configuration-driven design** — see Section 5.

---

## 5. Configuration Management

```
configs/
├── config.yaml              # top-level composition (Hydra defaults list)
├── data/
│   └── loan_dataset.yaml    # paths, schema reference, split ratios, seed
├── preprocessing/
│   └── default.yaml         # imputation strategy, encoding choice, scaling choice
├── feature_engineering/
│   └── default.yaml         # which derived features to enable
├── model/
│   ├── logistic_regression.yaml
│   ├── xgboost.yaml
│   └── random_forest.yaml
├── calibration/
│   ├── isotonic.yaml
│   └── platt.yaml
├── uncertainty/
│   └── conformal.yaml
├── responsible_ai/
│   └── fairness.yaml        # sensitive attributes to audit, fairness thresholds
├── human_ai/
│   └── decision_policy.yaml # confidence thresholds for auto vs. defer-to-human
├── training.yaml            # CV strategy, hyperparameter search space, compute budget
└── dashboard.yaml           # dashboard port, enabled pages, refresh behavior
```

**Why this structure**: Hydra-style composition means a single experiment is defined by *selecting* one file per group (`model=xgboost calibration=isotonic`) rather than duplicating whole config files. Every run's exact configuration is logged verbatim alongside its artifacts (Section 8), so any past result is reproducible from `configs/` + a git commit hash alone — no tribal knowledge required. Pydantic schemas in `loan_ai/config/schema.py` validate every YAML file at load time, so a typo (e.g. `n_estimator` instead of `n_estimators`) fails immediately with a readable error rather than silently using a default deep inside a library.

---

## 6. Data Flow / Architecture Diagram

```mermaid
flowchart TD
    A[Raw Dataset<br/>Loan_approval_dataset.csv] --> B[Data Validation<br/>loan_ai.data.schema]
    B --> C[Preprocessing<br/>cleaning, encoding, scaling]
    C --> D[Feature Engineering<br/>ratios, derived features]
    D --> E[Model Training<br/>loan_ai.models.trainer]
    E --> F[Probability Calibration<br/>isotonic / Platt / temperature]
    F --> G[Uncertainty Estimation<br/>conformal prediction / ensembles]
    E --> H[Explainable AI<br/>SHAP global + local]
    E --> I[Responsible AI Audit<br/>fairness + bias + robustness]
    G --> J[Decision Assistant<br/>loan_ai.decision_assistant.assistant]
    H --> J
    F --> J
    J --> K[Human-AI Decision Policy<br/>auto-approve / auto-reject / defer]
    K --> L[Interactive Dashboard<br/>Streamlit/Dash]
    I --> L
    K --> M[Feedback Loop<br/>human overrides logged]
    M -.retraining signal.-> E

    style A fill:#e8e8e8,stroke:#888
    style L fill:#cfe8ff,stroke:#357
    style K fill:#ffe9b3,stroke:#a70
```

Read as: raw data flows strictly forward through validation → preprocessing → feature engineering → training. From a trained model, three parallel branches consume it (calibration→uncertainty, XAI, responsible-AI audit) and converge in the **Decision Assistant**, which is the single point producing a `Decision` object consumed by the **Human-AI Decision Policy**. The dashboard visualizes both the decision stream and the responsible-AI audit. Human overrides captured in the feedback loop are a *dotted* line — they inform future retraining but never mutate the current run's artifacts.

---

## 7. Recommended Dependencies

| Library | Purpose | Why |
|---|---|---|
| `pandas` / `numpy` | Data manipulation | Standard, fastest path from CSV to feature matrix |
| `scikit-learn` | Pipelines, preprocessing, baseline models, calibration (`CalibratedClassifierCV`) | Consistent `fit`/`transform`/`predict` contract used as the interface backbone across the whole package |
| `xgboost` / `lightgbm` | Gradient boosting models | State of the art for tabular data of this size/shape; outperforms deep learning here |
| `pandera` | Data schema validation | Declarative, typed validation of the raw/processed DataFrames, fails fast on schema drift |
| `pydantic` | Config schema validation, typed `Decision` objects | Type-safe boundaries between config files and code, and between backend and dashboard |
| `hydra-core` / `omegaconf` | Configuration composition | Enables config-group overrides (`model=xgboost`) without editing files, standard for research-grade reproducibility |
| `mapie` or `crepes` | Conformal prediction | Off-the-shelf, well-tested distribution-free uncertainty intervals, avoids reimplementing conformal theory |
| `shap` | Explainability (global + local) | Most mature, model-agnostic explanation library with strong tree-model support (fast TreeSHAP for XGBoost) |
| `fairlearn` | Fairness metrics & mitigation | Purpose-built for demographic parity / equalized odds audits required by `responsible_ai` |
| `mlflow` | Experiment tracking, model registry | Tracks params/metrics/artifacts per run, backs the `artifacts/{experiment_id}/` convention |
| `dvc` | Data & artifact versioning | Git-friendly versioning for large CSVs/model binaries without bloating the git repo |
| `streamlit` | Interactive dashboard | Fastest path to an interactive, Python-only dashboard for tabular decision support; large ecosystem of plotting widgets |
| `pytest` + `pytest-cov` | Testing | Standard, integrates cleanly with CI coverage gates |
| `mypy` | Static type checking | Enforces the type-hint discipline required by the design principles |
| `ruff` | Linting/formatting | Fast, single tool replacing flake8+isort+black-lint |
| `loguru` (or stdlib `logging` + custom config) | Logging | Simple structured logging with minimal boilerplate |

---

## 8. Reproducibility

- **Random seeds**: a single seed value lives in `configs/config.yaml` and is threaded through `utils.seed.set_global_seed()` at the start of every pipeline entry point — covering `numpy`, `random`, and any model-library seed (e.g. `xgboost`'s `random_state`).
- **Configuration as the single source of truth**: no hyperparameter, path, or threshold is ever hardcoded in `loan_ai/` source; it always comes from a composed Hydra config object, which is itself saved as an artifact (`artifacts/{experiment_id}/config.yaml`) alongside the results it produced.
- **Experiment tracking**: every training run logs to MLflow — params (= the resolved config), metrics (from `evaluation`), and artifacts (model, calibrator, plots). The `experiment_id` becomes the join key between MLflow, `artifacts/`, and `outputs/`.
- **Versioning**: git for code, DVC for data/model binaries, so a `git commit` + `dvc.lock` pair fully pins "which code produced which data produced which model."
- **Logging**: every pipeline run writes a structured log (`outputs/logs/{experiment_id}.log`) capturing library versions, seed, config hash, and timing — sufficient to diagnose "why did this run differ from that one" without rerunning anything.
- **Environment pinning**: `pyproject.toml`/`requirements.txt` with exact pinned versions (or a lockfile via `uv`/`poetry`), so the Python environment itself is reproducible, not just the code.

---

## 9. Testing Strategy

Tests mirror the package 1:1 under `tests/unit/<module>/test_<file>.py`, plus a `tests/integration/` layer:

- **Unit tests** (fast, isolated): every transformer in `preprocessing`/`feature_engineering` tested with synthetic DataFrames for correct shape/dtype/edge cases (missing values, unseen categories). Every `Calibrator` and `UncertaintyEstimator` tested against known-closed-form cases (e.g. a perfectly calibrated input should pass through isotonic regression unchanged).
- **Contract tests**: `data.schema` validated against both valid and deliberately corrupted fixtures (wrong dtype, out-of-range `cibil_score`) to confirm it rejects bad data loudly.
- **Integration tests**: a small fixture dataset (10–20 rows) run through the *entire* `training_pipeline` end-to-end, asserting the pipeline completes and produces a `Decision`-shaped output — this catches wiring/interface breaks between modules that unit tests can't see.
- **Regression tests**: pin a trained toy model's expected metrics on the fixture dataset; CI fails if a refactor silently changes numeric behavior.
- **Property-based tests** (`hypothesis`) for pure functions like ratio feature engineering, to catch edge cases (zero income, zero loan amount) unit tests might miss.
- **Dashboard smoke test**: Streamlit apps are tested by asserting `decision_assistant`/`evaluation` calls the dashboard depends on return well-formed objects — not by testing the UI pixel-by-pixel.
- **CI gate** (`.github/workflows/`): lint (`ruff`) → type-check (`mypy`) → unit tests → integration tests → coverage threshold, on every push/PR.

---

## 10. Future Extensibility

This layout anticipates growth without restructuring:

- **New model type** (e.g. neural net) → new file in `models/`, one registry entry. Nothing else changes.
- **New data source** (e.g. streaming applications, a second dataset) → new loader in `data/loaders.py` + new schema; `preprocessing` onward is untouched because it only sees a validated DataFrame contract.
- **New regulatory requirement** (e.g. adverse action notices) → extends `responsible_ai/` and `xai/narrative.py`; doesn't touch `models/` or `calibration/`.
- **New deployment target** (e.g. a REST API instead of/alongside the dashboard) → add `loan_ai/api/` that calls `decision_assistant`, exactly like `dashboard/` does today. Both are thin presentation layers over the same core.
- **Multi-model ensembling / champion-challenger** → `models.registry` + `pipelines.training_pipeline` already support training multiple registered models from config; comparison logic slots into `evaluation/reports.py`.

---

## 11. Recommendations Before Implementing Module 1 (Data Engineering)

1. **Confirm the target schema** against the actual CSV (`loan_id, no_of_dependents, education, self_employed, income_annum, loan_amount, loan_term, cibil_score, residential_assets_value, commercial_assets_value, luxury_assets_value, bank_asset_value, loan_status`) — this becomes the first `pandera` schema in `data/schema.py`. Note the leading whitespace in column names/values in the raw CSV (` Graduate`, ` Approved`) — this is a data-cleaning concern to formalize in `preprocessing`, not to special-case ad hoc.
2. **Decide the sensitive/proxy attributes** for `responsible_ai` now (candidates: `education`, `self_employed`, possibly `no_of_dependents` as a proxy) — this shapes the `data.schema` and the fairness config from day one rather than retrofitted later.
3. **Pick the config-composition tool** (Hydra vs. plain OmegaConf vs. plain YAML+Pydantic) before writing `config/loader.py`, since it affects every other module's config-consumption pattern.
4. **Set up the repo skeleton + CI first** (empty package with `pyproject.toml`, `ruff`, `mypy`, `pytest`, GitHub Actions) before any real code, so Module 1 is developed against a working quality gate instead of retrofitting CI after code exists.
5. **Initialize git + DVC now**, even before Module 1, so every subsequent step is versioned from the start (this folder is not currently a git repository).

Once these five points are confirmed, Module 1 (Data Engineering: `data/loaders.py`, `data/schema.py`, `data/splitting.py`) is ready to implement.
