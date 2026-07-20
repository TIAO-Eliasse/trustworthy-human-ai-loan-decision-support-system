# Trustworthy Human-AI Loan Decision Support System

A research-grade AI system for loan approval decisions, combining Machine Learning,
Probability Calibration, Uncertainty Estimation, Explainable AI (XAI), Responsible AI,
Human-AI Collaboration, and an Interactive Dashboard.

> This README is written incrementally, module by module, as the project is built.
> See [`docs/architecture.md`](docs/architecture.md) for the full architecture design.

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
| 9. Responsible AI (fairness/bias audit) | Next |

> **Official model decision (2026-07-20)**: Module 5 onward builds on the **Stage B
> no-`cibil_score` model** (16 features, extended domain ratios) —
> `artifacts/calibration_no_cibil_extended/best_calibrated_model.pkl` — not the original
> `cibil_score`-included pipeline. See ["Trying to optimize the no-`cibil_score`
> model"](#trying-to-optimize-the-no-cibil_score-model--a-robust-negative-result) and
> [`notebooks/05_final_model_summary.ipynb`](notebooks/05_final_model_summary.ipynb) for
> the full rationale and performance report. **Important nuance**: for this specific
> model, calibration selected the *original, uncalibrated* Random Forest as best (Platt
> and isotonic both slightly overfit the weak signal on 640 samples) — so despite the
> filename, `best_calibrated_model.pkl` here is literally the plain, uncalibrated
> `RandomForestClassifier`, not a `CalibratedClassifierCV`. This is documented, not hidden:
> it's a real finding, and downstream code that unwraps a Random Forest
> (`loan_ai.uncertainty.variance.extract_random_forest`) already handles both cases.

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.10+. `requirements.txt` includes `ipykernel`, needed to run the
notebooks in `notebooks/` (e.g. from VS Code or Jupyter).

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
artifacts/                # Fitted pipeline, encoders, and models, saved with joblib (regenerable)
reports/                  # Validation/summary/metrics/CV JSON reports + figures (regenerable)
notebooks/                 # Interactive notebooks for manual inspection/testing
scripts/                    # CLI entry points (run_data_engineering.py, run_model_training.py, ...)
tests/                        # Unit tests, mirrors loan_ai/ structure
docs/                          # Architecture document and design decisions
```

Full rationale for this layout: [`docs/architecture.md`](docs/architecture.md).

---

## Module 1 — Data Engineering

Turns the raw `Loan_approval_dataset.csv` into clean, split, model-ready data, plus a
reusable preprocessing pipeline that Module 2 (Model Development) will load as-is.

### Run it

```bash
python scripts/run_data_engineering.py
```

Or explore it interactively in [`notebooks/01_module1_data_engineering_test.ipynb`](notebooks/01_module1_data_engineering_test.ipynb),
which calls the exact same `loan_ai` functions cell by cell so you can inspect every
intermediate result on your own data.

### Pipeline steps

1. **Load** (`loan_ai/data/loader.py`) — reads the raw CSV, strips whitespace from column
   names, fails loudly (`DataLoadError`) on a missing/empty/corrupt file.
2. **Validate** (`loan_ai/data/validator.py`) — on the *raw*, untouched data: missing
   values, duplicated rows, dtype consistency, invalid categorical/target values (vs.
   whitespace-only variants, which are distinguished from genuinely invalid values),
   out-of-range numerical values, target class distribution. Saved to
   `reports/validation_report.json`.
3. **Clean** (`loan_ai/preprocessing/preprocessor.py`) — structural cleaning only:
   whitespace stripped from string values, dtypes corrected, duplicate rows removed,
   rows with a missing target dropped. Statistical imputation is *not* done here (see
   step 6 — it must be learned from the training split only).
4. **Summarize + visualize** (`loan_ai/data/summary.py`, `loan_ai/data/visualization.py`)
   — descriptive statistics and 6 figures (class distribution, missing-values heatmap,
   histograms, boxplots, correlation heatmap, pairwise correlation matrix) saved to
   `reports/figures/`.
5. **Split** (`loan_ai/data/splitter.py`) — stratified train/validation/test split,
   configurable ratios and random seed, before any statistic is learned from the data.
6. **Preprocessing pipeline** (`loan_ai/preprocessing/pipeline.py`,
   `loan_ai/feature_engineering/`) — a single `sklearn.Pipeline` combining:
   - **Domain-informed financial indicators** (new columns, added before
     encoding/scaling) — not just raw preprocessing: these capture
     credit-risk relationships between variables that the raw columns don't
     express on their own. This mirrors how real credit-scoring teams work:
     they never model on raw balance-sheet fields alone, they build ratios
     that represent repayment capacity and financial strength.

     | Variable | Formula | Economic meaning | Interpretation |
     |---|---|---|---|
     | `total_assets_value` | sum of `residential_assets_value` + `commercial_assets_value` + `luxury_assets_value` + `bank_asset_value` | Overall wealth/financial strength of the applicant, independent of how it's distributed across asset classes. A single fragmented column can understate strength (e.g. low bank assets but high real estate). | Higher = stronger balance sheet, generally more capacity to weather repayment shocks or provide informal collateral. |
     | `loan_to_income_ratio` | `loan_amount / income_annum` | The classic **debt-burden ratio** used in underwriting (analogous to debt-to-income, DTI): how many years of gross income the loan represents. | Higher = the loan is large relative to what the applicant earns → higher relative repayment burden and default risk, even if both `loan_amount` and `income_annum` look unremarkable in isolation. |
     | `asset_to_loan_ratio` | `total_assets_value / loan_amount` | A **collateral-coverage / repayment-capacity** indicator: how many times over the applicant's total assets could cover the loan if income alone were insufficient. | Higher = more of a financial cushion behind the loan (assets could be liquidated or leveraged); values near or below 1 mean the applicant has little buffer beyond the loan itself. |
     | `income_per_dependent` | `income_annum / (no_of_dependents + 1)` | A **per-capita income / disposable-income proxy**: the same `income_annum` supporting 0 dependents vs. 5 dependents represents very different real repayment capacity, since household expenses scale with dependents. The `+1` includes the applicant in the household count. | Lower = income is stretched across more people → less discretionary income available for loan repayment, all else equal. |

     Division by zero (`income_annum` or `loan_amount` equal to 0) is turned
     into `NaN`, not an error — it's a valid if unusual input — and is
     imputed downstream by the pipeline's median imputer, like any other
     missing value. `income_per_dependent` never divides by zero thanks to
     the `+ 1` offset.
   - Numeric features: median imputation → standard scaling
   - Categorical features (`education`, `self_employed`): most-frequent imputation →
     one-hot encoding (`drop="if_binary"`, `handle_unknown="ignore"`)
   - **Fit exclusively on the training split**, only `.transform()`-ed on val/test, to
     avoid information leakage.
7. **Target encoding** (`loan_ai/feature_engineering/encoding.py`) — `loan_status`
   (Approved/Rejected) encoded to 0/1 via `TargetEncoder`, fit on train only.
8. **Persist** — processed `train.csv` / `val.csv` / `test.csv` to `data/processed/`; the
   fitted pipeline and target encoder to `artifacts/preprocessing/` via `joblib`, ready to
   be loaded unchanged by Module 2.

### Configuration

Everything above is driven by [`configs/data_engineering.yaml`](configs/data_engineering.yaml):
raw data path, target/id columns, numerical/categorical column lists, validation rules
(allowed categories, numeric ranges), split ratios, random seed, feature engineering
toggles, and output paths. Nothing in `loan_ai/` hardcodes these — change the YAML, not
the code.

### Known data-quality finding

Validation flags 28 rows with `residential_assets_value = -100000` (a genuine anomaly in
the source data, not a bug in this pipeline) — see `hard_failures` in
`reports/validation_report.json`. Not auto-corrected; needs a decision before/at Module 2
(treat as a missing-value sentinel? clip? leave as-is for tree-based models?).

### Tests

```bash
pytest tests/ -v
```

32 unit tests covering loading, validation, cleaning, splitting, encoding, custom
transformers, and the assembled pipeline — using small synthetic fixtures in
`tests/conftest.py`, never the real dataset.

---

## Module 2 — Model Development (Random Forest)

Trains, tunes, and robustly evaluates a Random Forest classifier on the Module 1
processed data, and saves **two** models: the tuned best model
(`artifacts/models/best_random_forest.pkl`) and the untuned baseline
(`artifacts/models/baseline_random_forest.pkl`) — see
["Two persisted models"](#two-persisted-models-tuned-vs-baseline) below for why both are
kept. Later modules (calibration, uncertainty, XAI, human-AI collaboration) can load
whichever is appropriate.

### Run it

```bash
python scripts/run_model_training.py
```

Requires Module 1 to have already run (reads `data/processed/{train,val,test}.csv`).
Takes a few minutes (hyperparameter search + repeated cross-validation + figure generation).

Or explore it interactively in [`notebooks/02_module2_model_training_test.ipynb`](notebooks/02_module2_model_training_test.ipynb),
which calls the same `loan_ai` functions step by step — baseline, each search phase,
repeated CV, final metrics, and all 8 figures displayed inline — so you can inspect every
intermediate result on your own data before trusting the one-shot script run.

### Why Random Forest, and why this validation strategy

Random Forest suits this dataset well: tabular data with mixed numeric/categorical
features, non-linear interactions (e.g. `cibil_score` x `loan_to_income_ratio`), a
class imbalance handled directly via `class_weight`, and no need for feature scaling
sensitivity. It also gives native `feature_importances_` — a first explainability
signal, precursor to the future SHAP-based XAI module.

Evaluation uses **Repeated Stratified 10-fold x 5-repeat Cross-Validation** (50 fits)
on the final model, rather than a single train/val score — this reports a genuine
mean/std/95% confidence interval instead of one number whose variance is unknown, in
keeping with the project's "trustworthy" and eventually uncertainty-aware goals.

### Pipeline steps

1. **Baseline model** (`loan_ai/models/random_forest.py`) — a Random Forest with
   reasonable default hyperparameters, evaluated *before* any tuning, to establish a
   reference point.
2. **Phase 1 — RandomizedSearchCV** (`loan_ai/models/optimization.py`) — searches a
   wide 7-dimensional space (`n_estimators`, `max_depth`, `min_samples_split`,
   `min_samples_leaf`, `max_features`, `bootstrap`, `class_weight`) cheaply, scored on
   ROC-AUC (threshold-independent, appropriate for the ~62/38 class imbalance).
3. **Phase 2 — GridSearchCV** — exhaustively searches a small grid built *around*
   Phase 1's winning point (numeric hyperparameters expanded to
   `{best - span, best, best + span}`; categorical ones held fixed) — far cheaper than
   an exhaustive grid over the full space.
4. **Repeated Stratified K-Fold CV** (`loan_ai/evaluation/metrics.py`) — 10 folds x 5
   repeats on the final tuned model, reporting mean/std/95% CI (t-distribution-based)
   for all 11 metrics below.
5. **Point evaluation** on validation and test (touched only once, at the end).
6. **9 Plotly figures** (`loan_ai/evaluation/plots.py`), saved as interactive `.html`
   + static `.png` to `reports/figures/model/`: ROC curve, Precision-Recall curve,
   confusion matrix, feature importance, **feature correlation with target**, learning
   curve, validation curve, hyperparameter search results (parallel coordinates), CV
   score distribution (per-metric box plots across the 50 folds).
7. **Persistence** — tuned best model to `artifacts/models/best_random_forest.pkl`;
   untuned baseline model to `artifacts/models/baseline_random_forest.pkl`; the fitted
   search objects to `artifacts/models/{randomized_search,grid_search}.joblib`; metrics
   (for both models, on validation *and* test), CV results, and a full config snapshot
   to `reports/model_*.json`.

### Metrics computed

Accuracy, Precision, Recall, Specificity, F1-score, Balanced Accuracy, ROC-AUC, PR-AUC,
Matthews Correlation Coefficient (MCC), Log Loss, Brier Score — see
`loan_ai/evaluation/metrics.py`.

### Inference

`loan_ai/models/predictor.py` provides a `Predictor` class that loads the Module 1
fitted preprocessing pipeline and the Module 2 fitted model together, and exposes
`predict()` / `predict_proba()` / `predict_labels()` on **raw** applicant data (never
re-fitting preprocessing) — this is what the future Human-AI Decision Assistant and
dashboard will call.

### Result on the real dataset — and why it's this good

Repeated CV on the final model: **ROC-AUC 1.000 ± 0.000** (95% CI [1.000, 1.000]),
accuracy 0.9995 ± 0.0014, F1 0.9993 ± 0.0019, MCC 0.9989 ± 0.0030 — matched by the
held-out test set (a perfectly diagonal confusion matrix: 0 false positives, 0 false
negatives on 641 test rows).

A result this clean deserves scrutiny rather than acceptance, so it was verified four
independent ways, none of which reuse this pipeline's own code (a bug specific to this
codebase couldn't explain all four):

1. **Target column excluded from features, confirmed by code, not just by eye**:
   `load_processed_splits` builds `feature_names` by excluding `config.data.target_column`;
   checked directly — `"loan_status" in data.feature_names` is `False`, 15 features exactly.
2. **No row overlap between train and test**: 0 rows in `test.csv` exactly match a row in
   `train.csv` on feature values.
3. **Feature correlation with target** (`plot_target_correlation`, new figure below):
   the strongest single feature, `cibil_score`, correlates at only **-0.76** with the
   target — nowhere near the ±1.0 a disguised copy of the target would show. Every other
   feature is below 0.11.
4. **Two models built from scratch outside `loan_ai`** (different code, different
   train/test split, different seed) on the same raw CSV:

   | Independent model | Features | Test accuracy | ROC-AUC |
   |---|---|---|---|
   | Logistic Regression | raw columns only | 92.9% | 0.976 |
   | Random Forest | raw columns only (no engineered ratios) | 98.0% | 0.996 |
   | This pipeline's tuned model | raw + engineered ratios + tuning | ~100% | 1.000 |

   The progression is exactly what a genuinely (near-)deterministically labeled dataset
   looks like, not a leak: a linear model plateaus below 93% because it can't capture the
   threshold/interaction structure; a plain Random Forest nearly closes the gap on raw
   columns alone; this project's engineered ratios (`loan_to_income_ratio`, etc.) and
   tuning close the rest. If a column were a disguised copy of the target, even the
   Logistic Regression would already be near 100% — it isn't.

Conclusion: this dataset (the well-known Kaggle "Loan Approval Prediction" set, common in
tutorials) is (near-)deterministically labeled from a handful of features, not a leakage
bug in this pipeline. Worth keeping in mind for later modules: calibration will have
little work to do on such confident/correct probabilities, and XAI will consistently
point to `cibil_score` as the dominant driver.

**A natural objection**: shouldn't a real credit-scoring model always make *some*
mistakes? In a real bank, yes — human repayment behavior is inherently uncertain. But
this is a synthetic/teaching dataset (a Kaggle staple used across many tutorials), very
likely generated from a fixed rule rather than sampled from real loan outcomes, so
near-perfect learnability is a property of *this specific dataset*, not a general claim
about credit risk modeling. The deliberate choice here is to report that honestly (model
kept as-is, no label noise injected, no predictive feature withheld to manufacture
errors) rather than force artificial imperfection into a documented, verifiable result —
manufacturing errors would be strictly less scientifically defensible than a well-evidenced
100%. The real limitation this creates is for *later* modules: with the model this
confident and correct, Probability Calibration and Uncertainty Estimation will have very
little genuine uncertainty to work with on this dataset, which is worth flagging
explicitly when those modules are built and interpreted.

### Two persisted models (tuned vs. baseline)

Rather than manufacture imperfection (label noise, withheld features — both rejected
above as scientifically indefensible), Module 2 keeps **two genuinely, independently
trained models**, both real outputs of the same pipeline, no manipulation:

| | `best_random_forest.pkl` (tuned) | `baseline_random_forest.pkl` (untuned) |
|---|---|---|
| Hyperparameters | RandomizedSearchCV → GridSearchCV optimized | Reasonable defaults (`configs/model_training.yaml`), no search |
| Test accuracy | 100% (0 errors / 641) | 99.69% (**2 errors** / 641) |
| Test recall | 1.0000 | 0.9917 |
| Test log loss | 0.0018 | 0.0580 |
| Test Brier score | 0.0002 | 0.0066 |
| Test confusion matrix | `[[399, 0], [0, 242]]` | `[[399, 0], [2, 240]]` |

The baseline is simply the same `RandomForestClassifier` *before* hyperparameter search
— not a weaker or handicapped model, just a less-tuned one — and it already produces
real, non-zero errors along with meaningfully non-degenerate log loss / Brier scores.
Both are evaluated on validation *and* test in `reports/model_metrics.json`
(`baseline_val_metrics`, `baseline_test_metrics`, `best_model_val_metrics`,
`best_model_test_metrics`).

**Decision: `baseline_random_forest.pkl` is the model later modules build on.**
Starting with **Module 3 (Probability Calibration)**, the untuned baseline —
not the tuned model — is the one loaded and carried forward through Uncertainty
Estimation, XAI, and the Human-AI Decision Assistant. It has genuine, non-zero
prediction errors and non-degenerate probabilities to actually calibrate and quantify
uncertainty over, which the tuned model (100% correct, near-0/1 probabilities) does not.
`best_random_forest.pkl` (the fully tuned model) stays saved and documented as the
best-possible-performance reference on this dataset, but is not the one later modules
consume by default.

### Feature selection utilities (target correlation)

`loan_ai/feature_engineering/features.py` adds `compute_target_correlation` (ranks
features by |Pearson correlation| with the target — the point-biserial correlation for
a 0/1 target) and `select_by_target_correlation` (filters features below a threshold).
Currently used as a **diagnostic only** — it produces the `target_correlation` figure
above and is not yet wired into training as an active filter, since Random Forest
already handles irrelevant features gracefully via its own importance-based splitting,
and every feature here already has a legitimate (if often small) correlation. Wiring it
in as an actual pre-training filter (and retraining on the reduced feature set) is a
natural next step if desired — ask before assuming this is wanted, since it would change
`best_random_forest.pkl`.

### Configuration

Everything above is driven by [`configs/model_training.yaml`](configs/model_training.yaml)
— baseline hyperparameters, search spaces/budgets, CV folds/repeats, and output paths.

### Tests

28 additional unit tests (`tests/unit/models/`, `tests/unit/evaluation/`) covering the
model builder, both search phases, all 11 metrics (including edge cases like
single-class input and small-sample confidence intervals), the predictor, and figure
generation — using small synthetic classification data, never the real dataset.

---

## Module 3 — Probability Calibration

Compares the raw ("original") model's probabilities against two calibrated versions
(Platt scaling, isotonic regression), evaluates all three on 14 metrics, and saves the
best-calibrated one as `artifacts/calibration/best_calibrated_model.pkl` — the input the
future Uncertainty Estimation, XAI, and Human-AI Decision Assistant modules will build on.

### Run it

```bash
python scripts/run_calibration.py
```

Requires Module 2 to have already run (reads `artifacts/models/baseline_random_forest.pkl`
and `data/processed/{val,test}.csv`).

Or explore it interactively in
[`notebooks/03_module3_calibration_test.ipynb`](notebooks/03_module3_calibration_test.ipynb),
which calls the same `loan_ai` functions step by step — raw probability analysis, both
calibrators, the full metric comparison, model selection, and all 7 figures displayed
inline.

### Why calibration, and why the baseline model

Random Forest probabilities are systematically miscalibrated: averaging votes across many
trees compresses predictions away from 0/1 even when the model discriminates classes
perfectly (Niculescu-Mizil & Caruana, 2005) — ROC-AUC and accuracy only measure *ranking*
quality, never whether the probability *number itself* means anything. A trustworthy
system needs both: later modules (Uncertainty Estimation, Human-AI decision routing,
selective prediction) all consume the raw probability value directly, so miscalibration
here would propagate and amplify downstream.

This is exactly why Module 2's decision to keep the **baseline** model (not the tuned one)
matters here: the tuned model is 100% correct with near-0/1 probabilities and has nothing
genuine left to calibrate. The baseline has real prediction uncertainty, which is what
makes this module's before/after comparison meaningful rather than trivial.

### Pipeline steps

1. **Load + analyze raw probabilities** (`loan_ai/calibration/utils.py`) — the untuned
   base model's raw `P(y=1)` on the validation set is summarized (min/max/mean/std,
   percentiles, fraction confidently low/high/near-boundary) *before* any calibration.
2. **Fit calibrators on validation** (`loan_ai/calibration/calibrator.py`) — Platt scaling
   (sigmoid) and isotonic regression, both via `sklearn.calibration.CalibratedClassifierCV`
   wrapping the base model in `sklearn.frozen.FrozenEstimator` (the modern sklearn 1.6+
   API — `cv="prefit"` is gone). `FrozenEstimator` guarantees `.fit()` never touches the
   base Random Forest — only the calibration transform is learned, and only on the
   validation split, disjoint from the data the base model was trained on. A small
   registry (`CALIBRATION_METHODS` dict) makes adding a third method later (e.g.
   scikit-learn 1.8's temperature scaling) a one-line change.
3. **Evaluate on test, once** (`loan_ai/calibration/evaluation.py`) — every model
   (original + each calibrator) predicts on the held-out test set for the first and only
   time; metrics are never used to pick anything.
4. **14 metrics per model** (`loan_ai/calibration/metrics.py`, reusing Module 2's
   `compute_classification_metrics` — never duplicated): Accuracy, Precision, Recall,
   Specificity, F1, Balanced Accuracy, ROC-AUC, PR-AUC, MCC, Log Loss, Brier Score,
   **Expected Calibration Error (ECE)**, **Maximum Calibration Error (MCE)**, and
   **Negative Log Likelihood (NLL)**. Meaning of the calibration-specific three:
   - **ECE**: count-weighted average, across confidence bins, of `|accuracy - confidence|`
     — the headline calibration number; 0 = perfectly calibrated.
   - **MCE**: the single *worst* bin's gap, not an average — catches localized
     miscalibration ECE's averaging can hide.
   - **NLL**: total (summed, not averaged) negative log likelihood — distinct from
     `log_loss`, which is the mean; NLL scales with sample size and is what a
     maximum-likelihood fitting procedure actually minimizes.
5. **Model selection** (`select_best_calibrated_model`) — ranked by **ECE first, Brier
   Score as tie-break**, deliberately *not* by accuracy/ROC-AUC: monotonic calibration
   transforms don't change ranking in principle, so judging them on a ranking metric would
   defeat the point of calibrating at all.
6. **7 Plotly figures** (`loan_ai/calibration/plots.py`), saved as interactive `.html` +
   static `.png` to `reports/figures/calibration/`: Calibration Curve (all models
   overlaid), Reliability Diagram (per-model accuracy-vs-confidence bars, Guo et al. 2017
   style), Confidence Histogram, Probability Distribution (by true class), Calibration
   Error per bin, Confidence vs. Accuracy scatter, and a focused Before-vs-After
   comparison.
7. **Persistence** — best calibrated model to
   `artifacts/calibration/best_calibrated_model.pkl`; both individual calibrators to
   `artifacts/calibration/calibrated_{sigmoid,isotonic}.pkl`; full metrics + selection
   justification to `reports/calibration_report.json`.

### Result on the real dataset

| Model | ECE | MCE | Brier | Log Loss | Accuracy |
|---|---|---|---|---|---|
| Original (uncalibrated) | 0.0539 | 0.5033 | 0.0066 | 0.0580 | 0.9969 |
| Platt Scaling (Sigmoid) | 0.0063 | 0.4221 | 0.0009 | 0.0069 | 1.0000 |
| **Isotonic Regression (selected)** | **0.0006** | 0.3636 | **0.0002** | **0.0007** | 1.0000 |

Calibration substantially improved every metric — ECE dropped nearly 100x (0.054 → 0.0006)
— confirming the baseline model's raw probabilities really were miscalibrated, and that
isotonic regression (more flexible, non-parametric) captured the correction better than
Platt's single-sigmoid shape on this data. The `before_after_calibration` figure shows why:
the original model's probabilities jump almost directly from ~0 to ~1 around the 0.4-0.5
mark rather than tracing the diagonal, while isotonic pulls the curve back toward it. Note
MCE stays comparatively high even after calibration (0.36) — a reminder that a low ECE can
still hide one sparse, harder-to-calibrate confidence region, which is exactly what MCE is
for.

### Configuration

Everything above is driven by [`configs/calibration.yaml`](configs/calibration.yaml) —
which model to calibrate, which methods to fit, number of bins for ECE/MCE, and output
paths.

### Tests

29 unit tests (`tests/unit/calibration/`) covering the binning utilities, ECE/MCE/NLL
against hand-computed expected values, the calibrator registry (including a test that
`FrozenEstimator` genuinely never refits the base model), model selection ranking logic,
end-to-end pipeline execution, and figure generation — using small synthetic data, never
the real dataset. (Note: `pyproject.toml` now sets `--import-mode=importlib` for pytest,
needed once multiple test subpackages have same-named files like `test_metrics.py`.)

---

## Module 4 — Uncertainty Estimation

Answers four questions for every prediction: how confident is the model, is this
prediction reliable, is it uncertain, and should it be referred to a human? Outputs a
per-sample uncertainty profile and three data-driven decision-routing thresholds that
**Module 5 (Human-AI Collaboration)** will consume directly.

### Run it

```bash
python scripts/run_uncertainty.py
```

Requires Module 3 to have already run (reads
`artifacts/calibration/best_calibrated_model.pkl` and `data/processed/{val,test}.csv`).

Or explore it interactively in
[`notebooks/04_module4_uncertainty_test.ipynb`](notebooks/04_module4_uncertainty_test.ipynb),
which calls the same `loan_ai` functions step by step — every measure, threshold
discovery, selective prediction, all 11 figures, and the comparison analysis below,
displayed inline.

### Confidence vs. uncertainty, and aleatoric vs. epistemic

Confidence (`max(p, 1-p)`) is a property of one prediction's probability; it says nothing
about whether that probability itself is trustworthy. Aleatoric uncertainty is
irreducible noise in the data, captured by the calibrated probability's own entropy.
Epistemic uncertainty is the model's lack of knowledge — captured for free by Random
Forest's tree-to-tree disagreement, since it is literally an ensemble of independently
randomized learners. This module computes both families of measure so a confidently
*wrong* prediction (high confidence, high tree disagreement) is still catchable — see the
comparison finding below, where this distinction turns out to matter concretely.

### Pipeline steps

1. **Load + verify calibration** (`loan_ai/uncertainty/report.py`, reusing Module 3's
   `compute_calibration_metrics`) — confirms the calibrated model is still well-calibrated
   on test before trusting any uncertainty measure built on top of its probabilities.
2. **Five uncertainty measures** computed on validation (threshold discovery) and test
   (final reporting):
   - **Confidence** (`confidence.py`) — `max(p, 1-p)`.
   - **Margin confidence** (`confidence.py`) — `|2p - 1|`, generalizes to multi-class.
   - **Predictive entropy** (`entropy.py`) — Shannon entropy of the calibrated
     probability; total uncertainty (aleatoric + whatever epistemic uncertainty already
     reached the averaged probability).
   - **Random Forest voting variance / disagreement** (`variance.py`) — Bernoulli
     variance and minority-vote fraction of the 300 trees' *hard* class votes; the
     epistemic-uncertainty signal specifically. Requires unwrapping the real
     `RandomForestClassifier` from inside `CalibratedClassifierCV(FrozenEstimator(...))`
     — `extract_random_forest()` handles this, tested directly.
   - **Prediction variance** (`variance.py`) — variance of the trees' individual *soft*
     `P(y=1)` outputs; a finer-grained epistemic signal than the hard-vote version.
   - A **composite uncertainty score** (`report.py`) min-max-normalizes entropy and
     prediction variance against their theoretical maxima (`ln(2)` and `0.25`
     respectively) and averages them into one `[0, 1]` index, used for the
     uncertainty-side figures and CSV column.
3. **Confidence tiers** (`thresholds.py`) — Very Low/Low/Medium/High/Very High, from
   **quantiles of the validation confidence distribution** — never arbitrary constants.
4. **Data-driven decision thresholds** (`thresholds.py`) — Automatic AI Decision, Human
   Review, Senior Expert Review, discovered by scanning validation confidence values for
   the lowest cutoff whose retained error rate stays within a risk budget expressed as a
   *multiple of the model's own overall error rate* (default: auto ≤ 0.5x, human ≤ 1.0x)
   — so the thresholds adapt to how good the model actually is, rather than a hardcoded
   "0.9" that means something different for every model.
5. **Selective prediction + risk-coverage analysis** (`risk_analysis.py`,
   `selective_prediction.py`) — coverage, risk, selective accuracy, selective error across
   a threshold grid on the test set, summarized by the Area Under the Risk-Coverage Curve
   (AURC; lower is better).
6. **11 Plotly figures** (`loan_ai/uncertainty/plots.py`): Confidence Histogram, Entropy
   Histogram, Prediction Variance Histogram, Confidence Distribution (by correctness),
   Uncertainty Distribution (by correctness), Confidence vs. Accuracy, Uncertainty vs.
   Accuracy, Risk-Coverage Curve, Coverage-Accuracy Curve, Selective Prediction Curve
   (vs. threshold, dual-axis), and a Confidence Calibration verification plot.
7. **Outputs** (`report.py`) — `reports/confidence_scores.csv` (lean: confidence, margin,
   tier), `reports/uncertainty_scores.csv` (full per-sample profile: every measure +
   predicted/true label + decision route), `reports/risk_coverage_results.csv` (the
   selective-prediction table), `reports/uncertainty_thresholds.json` (thresholds + tier
   edges + justification + calibration check), and `reports/uncertainty_report.md` — a
   human-readable Markdown summary answering the four scientific questions directly.

### Result on the real dataset — and an honest complication

Running Module 4 on `best_calibrated_model.pkl` (per Module 3's decision) revealed that
**the calibrated model is 100% correct on both validation and test** — isotonic
calibration happened to fix the baseline's 2 remaining test errors as a side effect of
recalibrating the decision boundary. This makes the confidence-based thresholds and AURC
**degenerate**: overall validation error rate = 0, so every decision threshold collapses
to a single point (`auto_threshold = human_threshold = 1.0`), and AURC = 0.0000. This is
an honest consequence of the data, not a bug — but it leaves little for selective
prediction to demonstrate on *this* model.

**What still shows real signal**: even though calibrated confidence saturates near 1.0
almost everywhere (test median = 1.0, mean = 0.9994), the raw ensemble's tree-to-tree
disagreement does **not** — 638 of 641 test samples show nonzero `voting_variance`, up to
the theoretical maximum of 0.25. This is exactly the aleatoric/epistemic distinction made
concrete: the calibrated probability says "certain," but the trees underneath still
visibly disagree on many of those same cases.

**Comparison analysis** (`configs/uncertainty_uncalibrated_comparison.yaml`, same
`loan_ai/uncertainty` code, pointed at the *uncalibrated* baseline model instead — see
`notebooks/04_module4_uncertainty_test.ipynb` section 8): this model still has 2 real test
errors, giving a non-degenerate risk-coverage curve (AURC ≈ 4.9e-6, not exactly 0) and
meaningful thresholds (`auto_threshold=0.62`, `human_threshold=0.537`, derived from a
validation error rate of 0.31%). The result is the strongest validation in this project
that the uncertainty framework measures something real: **both of the model's actual
mistakes have confidence ≈ 0.5 (the theoretical minimum), entropy ≈ `ln(2)` (the
theoretical maximum), and voting variance ≈ 0.25 (the theoretical maximum)** — all three
independent measures agree, and the decision-routing logic correctly escalates precisely
those two cases to Senior Expert Review, nothing else.

### Configuration

Everything above is driven by [`configs/uncertainty.yaml`](configs/uncertainty.yaml) —
which calibrated model to analyze, number of confidence tiers, risk-coverage threshold
grid size, entropy log base, and the two risk-budget factors behind threshold discovery.
[`configs/uncertainty_uncalibrated_comparison.yaml`](configs/uncertainty_uncalibrated_comparison.yaml)
reuses the identical pipeline against the uncalibrated baseline model for the comparison
above — nothing about the official deliverables changes.

### Tests

38 unit tests (`tests/unit/uncertainty/`) covering every measure against hand-computed
expected values (entropy at p=0.5, 0/1; confidence bounds; margin formula), the
`FrozenEstimator`-unwrapping logic for both plain and calibrated models, threshold
discovery and routing logic, the risk-coverage curve and AURC (including a
zero-risk/zero-AURC edge case), selective prediction table construction, figure
generation, and full end-to-end pipeline execution with real output-file assertions —
using small synthetic data, never the real dataset.

---

## Feature Ablation Study — Without `cibil_score`

`cibil_score` is not raw applicant data — it is itself the output of a third-party credit
bureau's proprietary model (TransUnion CIBIL), computed independently of this dataset from
the applicant's credit history. It is not a leakage bug (correlation with the target is
-0.76, not ±1.0 — see Module 2), but it alone accounts for ~85% of feature importance in
the official pipeline. This ablation asks: what does the model learn from the applicant's
*own* raw financial data (income, loan amount, assets, dependents, education,
self-employment) once that single dominant external score is removed?

**Run it** — the exact same code as the official pipeline, four parallel config files,
official outputs untouched:

```bash
python scripts/run_data_engineering.py --config configs/data_engineering_no_cibil.yaml
python scripts/run_model_training.py   --config configs/model_training_no_cibil.yaml
python scripts/run_calibration.py      --config configs/calibration_no_cibil.yaml
python scripts/run_uncertainty.py      --config configs/uncertainty_no_cibil.yaml
```

No source code changes were needed for this — purely a consequence of the config-driven
design established since Module 1: excluding a column from `columns.numerical` is enough
to remove it from the feature matrix everywhere downstream (`data/processed_no_cibil/`,
`artifacts/models_no_cibil/`, `artifacts/calibration_no_cibil/`,
`reports/*_no_cibil.{json,csv,md}`, `reports/figures/*_no_cibil/`).

(Two follow-up optimization attempts — a more robust search and additional feature
engineering — *did* need small, config-gated source changes; see "Trying to optimize the
no-`cibil_score` model" below, with its own `configs/*_no_cibil_extended.yaml` commands.)

### Result: the model collapses to near-chance

| | With `cibil_score` (official) | Without `cibil_score` (ablation) |
|---|---|---|
| Test accuracy (tuned model) | 100% | **60.1%** |
| Test ROC-AUC (tuned model) | 1.000 | **0.598** |
| Test log loss (tuned model) | 0.0018 | **0.627** |
| Calibrated ECE (best method) | 0.0006 | **0.0191** |
| Calibrated Brier score | 0.0002 | **0.219** |
| AURC (selective prediction, test) | ~0 (degenerate) | **0.269** |
| Automatic AI Decision coverage | 100% (degenerate) | **20.5%** (at 17.6% residual risk) |
| Overall validation error rate | 0% | **37.2%** |

Without `cibil_score`, ROC-AUC of 0.598 is barely above 0.5 (random guessing) — the
remaining raw applicant features carry very little independent signal for predicting
`loan_status` *in this specific dataset*. This is strong indirect evidence that the
dataset's labels were generated primarily (perhaps close to exclusively) as a function of
`cibil_score` — consistent with everything found during the earlier leakage investigation
(Module 2): a simple `cibil_score >= 550` rule alone already reached 95.4% accuracy.

### Why this ablation is exactly what Modules 3 and 4 needed

Every prior module's calibration/uncertainty analysis was constrained by the same honest
problem: a near-perfectly-separable dataset leaves little genuine uncertainty to
calibrate or quantify. This ablation model has real, substantial uncertainty everywhere:

- **Raw validation probabilities cluster near the decision boundary**: 49.5% of
  predictions fall in [0.4, 0.6] (vs. essentially 0% for the official model).
- **Calibration has real, non-trivial work to do**: ECE drops from 0.064 (uncalibrated)
  to 0.019 (isotonic) — a genuine, meaningful correction, not a rounding artifact.
- **Data-driven thresholds are non-degenerate**: Automatic AI Decision requires
  confidence ≥ 0.66 and only covers 20.5% of cases (even then at 17.6% residual risk);
  Human Review covers the rest at confidence ≥ 0.52; only 1 test sample is uncertain
  enough to escalate to Senior Expert Review under this policy.
- **The risk-coverage curve is a genuine, textbook selective-prediction curve**: risk
  rises smoothly from ~0 (at ~5% coverage, the most confident predictions) to the full
  37% error rate (at 100% coverage) — see
  `reports/figures/uncertainty_no_cibil/risk_coverage_curve.png`.

This complements rather than replaces the official pipeline: `best_calibrated_model.pkl`
(with `cibil_score`) remains the production-quality reference for later modules, while
this ablation is the evidence base for anyone asking "is this project's calibration and
uncertainty machinery actually doing something?" — yes, demonstrably, once given a problem
with real signal-to-noise trade-offs to work with.

### Trying to optimize the no-`cibil_score` model — a robust negative result

Given the ~60% accuracy / ~0.60 ROC-AUC ceiling above, two legitimate optimization
attempts were made before concluding the ceiling is real rather than a search artifact:

```bash
# Stage A -- more robust search, same features as configs/*_no_cibil.yaml
python scripts/run_model_training.py --config configs/model_training_no_cibil.yaml

# Stage B -- Stage A's search settings + 2 extra engineered features
python scripts/run_data_engineering.py --config configs/data_engineering_no_cibil_extended.yaml
python scripts/run_model_training.py   --config configs/model_training_no_cibil_extended.yaml
python scripts/run_calibration.py      --config configs/calibration_no_cibil_extended.yaml
python scripts/run_uncertainty.py      --config configs/uncertainty_no_cibil_extended.yaml
```

**Stage A — more robust hyperparameter search.** The first no-`cibil_score` search run
(above) had a suspicious symptom: the "tuned" model scored *worse* than the untuned
baseline on held-out data. Root cause, diagnosed before changing anything: with such a
weak signal, a single 5-fold CV pass during search is noisy enough that the "best"
hyperparameters found are largely fitting fold noise, not a real improvement — and the
search had also traded away `class_weight="balanced"` for a noise-level AUC gain, at a
real cost to minority-class recall (0.24 → 0.18).

Two general (not ablation-specific) improvements were added to `loan_ai/models/optimization.py`
and the config schema, config-gated so the **official pipeline's behavior is unchanged**
(`cv_repeats: 1` by default, exactly reproducing the prior `StratifiedKFold` behavior):
- `cv_repeats` — runs `RepeatedStratifiedKFold` instead of a single `StratifiedKFold` pass
  during search, averaging out fold-assignment noise. Set to `3` for this ablation (15
  folds evaluated per candidate instead of 5).
- `class_weight_options` — restricts which `class_weight` values Phase 1 search may pick;
  set to `["balanced"]` here so the search can't trade balancing away, matching the
  baseline's fixed setting for a fair comparison.

Result: **CV ROC-AUC 0.6015 ± 0.0301 (95% CI [0.593, 0.610])** — statistically the same
ceiling as before, now with a trustworthy confidence interval instead of one noisy score.
Balanced accuracy and recall improved substantially (recall 0.24 → 0.53 on validation)
at the expected cost of raw accuracy (60.6% → 55.8%) — the model became fairer, not
"better" in an absolute sense, exactly as intended by fixing `class_weight`.

**Stage B — additional feature engineering.** Two more domain-ratio features were added
to `loan_ai/feature_engineering/transformers.py`, gated by a new
`feature_engineering.add_extended_ratios` config flag (off by default, so the official
14-feature pipeline is unaffected):
- `debt_service_ratio` = `(loan_amount / loan_term) / income_annum` — an annualized
  repayment burden, more precise than `loan_to_income_ratio` alone since it accounts for
  the repayment period.
- `dependents_adjusted_burden` = `loan_to_income_ratio * (no_of_dependents + 1)` — an
  explicit interaction term between debt burden and household size.

Result: **CV ROC-AUC 0.5960 ± 0.0307 (95% CI [0.587, 0.605])** — statistically
indistinguishable from Stage A (overlapping confidence intervals). The new features did
not move the ceiling.

| | Original search | Stage A (robust search) | Stage B (+ features) |
|---|---|---|---|
| CV ROC-AUC (95% CI) | 0.601 (single noisy fold) | 0.602 [0.593, 0.610] | 0.596 [0.587, 0.605] |
| Test accuracy (tuned) | 60.1% | 55.4% | 59.1% |
| Test recall (tuned) | 0.17 | 0.49 | 0.33 |

**Conclusion**: the ~0.60 ROC-AUC ceiling is robust to both search quality and additional
feature engineering — a genuine, repeatable negative result, not a fluke of one under-powered
search. This reinforces the Stage-A-level finding: `cibil_score` isn't just *the most
important* feature in the official model, it appears to carry nearly all of the
learnable signal in this dataset; the applicant's other raw financial attributes carry
very little independent predictive power for `loan_status` here. One incidental finding
worth noting: Stage B's calibration step (`configs/calibration_no_cibil_extended.yaml`)
selected the **original, uncalibrated model** as best (lowest ECE) — both Platt and
isotonic calibration slightly *overfit* the weak signal on only 640 calibration samples
and made things worse. This is a useful confirmation that the model-selection logic in
`select_best_calibrated_model` genuinely compares rather than assuming a calibrated
variant always wins.

All three no-`cibil_score` variants (original search, Stage A, Stage B) and their full
Module 2/3/4 outputs remain on disk (`artifacts/models_no_cibil*`,
`artifacts/calibration_no_cibil*`, `reports/*_no_cibil*`) for inspection.

**Stage B was chosen as the official model for Module 5 onward** (see the callout at the
top of this README), despite showing no measurable improvement over Stage A. This is a
legitimate choice, not a contradiction of the negative result above: the two are
statistically tied, Stage B's extra features remain available (more complete) rather
than deficient in any measurable way, and it's the finer-grained applicant-level dataset
for future modules (XAI, Human-AI Decision Assistant) to explain against. The single
caveat worth carrying forward is the calibration nuance already noted: Stage B's
"calibrated" model is, for this dataset, actually the original uncalibrated Random
Forest — Module 5+ should keep that in mind if it assumes calibrated probabilities.

---

## Module 5 — Human-AI Collaboration

Turns Module 3's calibrated probabilities and Module 4's uncertainty measures into an
operational decision: for every test-set applicant, should the AI decide alone, or should
a human? This is deliberately **not** `if confidence > threshold`. It is an explicit
expected-cost minimization over four candidate actions (Approve / Reject / Human Review /
Senior Expert Review), with configurable business rules layered on top as safety rails
that can only demand *more* human oversight than cost-minimization alone would choose,
never less.

### Run it

```bash
python scripts/run_human_ai.py
```

Defaults to the official Stage B no-`cibil_score` model (see the callout at the top of
this README): reads `artifacts/calibration_no_cibil_extended/best_calibrated_model.pkl`
and `data/processed_no_cibil_extended/{val,test}.csv`.

### Why collaboration, not full automation

Module 4 established that even a well-calibrated model has residual error concentrated in
specific, identifiable regions (low confidence, high tree disagreement). Automating
everything spends that error budget uniformly, including on the cases where a mistake is
most expensive; routing everything to a human discards the AI's genuine reliability on the
easy majority of cases. This module allocates human judgment — a scarce, costly resource —
only where it changes the expected outcome.

**Human-in-the-Loop vs. on-the-Loop vs. in-Command**: Human/Senior Review decisions are
Human-in-the-Loop (a person decides this specific case before it's final). Automatic
Approval/Rejection decisions are Human-on-the-Loop (a person set and can audit the policy,
without touching each instance). Every threshold and cost in this module lives in YAML,
never hardcoded — the Human-in-Command layer that can revise the policy itself at any time.

**Why calibration and uncertainty are prerequisites**: an uncalibrated probability
misstates real risk — routing on it would automate on false confidence. Uncertainty
(entropy, tree disagreement) is a distinct, complementary signal: two samples can share a
calibrated probability yet differ sharply in how much the model's own trees disagree
internally, which a probability alone cannot reveal.

### Pipeline steps

1. **Expected-cost framework** (`cost_model.py`) — for each of the four actions, computes
   the expected cost given the calibrated `P(y=1)` ("Rejected"): approving costs
   `P(Rejected) × cost_false_approval`, rejecting costs `P(Approved) × cost_false_rejection`,
   human/senior review cost a flat, configurable operational price. The cheapest action per
   sample is the default decision (`select_min_cost_action`).
2. **Business rules** (`routing_rules.py`) — four independent escalation floors, each
   demanding at least Human Review when triggered: composite uncertainty too high, Random
   Forest voting disagreement too high, loan amount above a validation-derived
   high-exposure quantile, or (a global check) test-set ECE above a calibration-quality
   ceiling. New rules can be added here without touching any other file.
3. **Decision policy** (`decision_policy.py`) — combines the cost-minimizing action and the
   business-rule floor by ordinal severity (automatic < human < senior) and keeps the
   stricter of the two, producing one of four states: **Automatic Approval, Automatic
   Rejection, Human Review, Senior Expert Review**.
4. **Router** (`router.py`) — orchestrates the above for a dataset split: computes the
   Module 4 uncertainty profile (reusing `loan_ai.uncertainty`, never duplicating it),
   verifies calibration quality, derives the high-exposure threshold from validation, and
   assembles the full per-sample audit table.
5. **Simulation** (`simulation.py`) — five comparison policies run on the identical test
   set: **Always AI**, **Always Human**, **Confidence Threshold** (the naive baseline this
   module deliberately avoids as its *only* mechanism), **Risk-Based Routing** (Module 4's
   own data-driven thresholds, reused as a baseline), **Cost-Based Routing** (this module's
   cost model with no business rules), and **Adaptive Routing** (cost + business rules —
   the proposed policy).
6. **Evaluation** (`evaluation.py`) — per policy: automation rate, human intervention rate,
   *measured* selective accuracy (real labels, automatic decisions only), realized cost,
   human savings vs. Always Human. `illustrative_overall_accuracy` additionally assumes a
   configurable human accuracy for the samples sent to a human — a documented modeling
   assumption (this dataset has no recorded human-review outcomes), kept in a separate
   field from the measured numbers so it can never be mistaken for one.
7. **9 Plotly figures** (`plots.py`): Decision Distribution, Decision Flow Sankey (model
   prediction → final decision), Coverage vs. Selective Accuracy by Policy, Human Workload
   by Policy, Expected Cost Curve (sweeping the human-review cost parameter), Routing
   Distribution by Policy, Automation Rate by Policy, Risk vs. Coverage, and Confidence
   Distribution by Decision State.
8. **Outputs** (`report.py`) — `reports/routing_results_no_cibil_extended.csv` (full
   per-sample audit trail: every cost, every triggered rule, final decision),
   `reports/automation_statistics_no_cibil_extended.csv` (one row per policy),
   `reports/decision_summary_no_cibil_extended.json` (headline numbers + business-rule
   trigger rates), and `reports/human_ai_report_no_cibil_extended.md`.

### Result on the real dataset

With the default cost ratios (false approval 5x false rejection, senior review 2x standard
review) on the ~0.60 ROC-AUC no-`cibil_score` model, the expected-cost math is
self-limiting by design: approving is only cheaper than a 0.3-cost review when
`P(Rejected) < 0.06`, and rejecting only when `P(Rejected) > 0.7` — a narrow band on a weak
model. **Adaptive Routing automates 6.9% of test cases (44 of 641) at 100% selective
accuracy** on those automatic decisions, versus 100% coverage / 60.5% accuracy for Always
AI. The dominant business-rule triggers are the uncertainty ceiling (91.1% of samples) and
voting-disagreement ceiling (89.5%) — expected, given the model's weak overall signal;
the high-exposure rule fires on 11.4% (by construction, ~10%); the global calibration gate
never fires (test ECE = 0.045, well under the 0.15 ceiling). Adaptive Routing's total
realized cost (179.1) is close to, but slightly above, pure Cost-Based Routing (175.8) —
the business rules trade a small amount of cost-efficiency for additional safety margin,
exactly as designed: they can only push toward *more* caution, never less.

| Policy | Automation rate | Selective accuracy | Human workload | Total realized cost |
|---|---|---|---|---|
| Always AI | 100.0% | 60.5% | 0.0% | 1001.0 |
| Always Human | 0.0% | n/a | 100.0% | 192.3 |
| Confidence Threshold | 22.0% | 75.2% | 78.0% | 321.0 |
| Risk-Based Routing | 26.2% | 75.6% | 73.8% | 342.9 |
| Cost-Based Routing | 8.6% | 100.0% | 91.4% | 175.8 |
| **Adaptive Routing** | **6.9%** | **100.0%** | **93.1%** | **179.1** |

This is consistent with the dataset's known ceiling (Feature Ablation Study, above): with
so little genuine signal once `cibil_score` is removed, the honest, cost-optimal answer is
to automate only a small, highly-reliable slice and route the rest to a human — exactly
what both cost-aware policies converge on, unlike the naive thresholds.

### Configuration

Everything above is driven by
[`configs/human_ai_no_cibil_extended.yaml`](configs/human_ai_no_cibil_extended.yaml): the
four cost parameters, the four business-rule thresholds, and the two simulation parameters
(assumed human accuracy, confidence-threshold baseline cutoff). The Pydantic schema lives
in `loan_ai/utils/config.py` alongside every other module's configuration (`HumanAIConfig`
and friends) — Module 5 deliberately does not introduce its own `config.py`, to keep the
project's single-source-of-truth config convention intact.

### Tests

29 unit tests (`tests/unit/human_ai/`): expected-cost arithmetic and action selection,
each business rule in isolation plus their combination (strictest-rule-wins), the
cost/rule severity-combination logic (including that a floor can escalate but never
downgrade a cost-minimizing action), every simulation policy, evaluation metrics (measured
selective accuracy vs. the documented human-accuracy assumption, human-savings
accounting), and full end-to-end pipeline execution with real output-file assertions —
using small synthetic data, never the real dataset.

---

## Module 6 — Explainable AI

A reusable XAI engine over the final production model: global explanations (what the
model relies on overall), local explanations (why *this* applicant got *this* decision),
counterfactuals (the minimal change that would flip a rejection), an interactive what-if
simulator, feature-interaction analysis, and a template-based natural-language generator —
all built once in `loan_ai/xai/` so the Dashboard and AI Decision Assistant modules can
reuse the exact same `LoanExplainer` rather than re-deriving explanations.

### Run it

```bash
python scripts/run_xai.py
```

Defaults to the official Stage B no-`cibil_score` model. Requires Modules 1 and 3 to have
already run (reads the fitted preprocessing pipeline + target encoder, and
`artifacts/calibration_no_cibil_extended/best_calibrated_model.pkl`). Takes several
minutes end to end — the SHAP interaction-value step (Step 5) is the dominant cost.

### Why Explainable AI matters here, briefly

A credit denial is legally required to be explainable in most jurisdictions (e.g. ECOA/Reg
B adverse-action notices in the US, the EU AI Act's high-risk classification for credit
scoring) and serves three different audiences: the **auditor** (is the model relying on
legitimate criteria?), the **human reviewer** from Module 5 (who needs a real reason to
act on an escalated case, not just a cost number), and the **applicant** (who has a right
to understand, and contest, a decision about them). Global and local explanations answer
different questions — "what does the model rely on overall" vs. "why did *this* applicant
get *this* decision" — and SHAP is what makes both consistent with each other: local
Shapley-value attributions aggregate exactly into the global ranking, unlike PDP (an
average marginal curve, misleading under correlated features) or ICE (PDP without
averaging, revealing heterogeneity but not exact per-instance credit assignment). SHAP's
`TreeExplainer` computes **exact** Shapley values for a Random Forest in polynomial time —
no approximation trade-off, unlike KernelSHAP for an arbitrary black-box model.

### Architecture: raw space vs. processed space

The fitted preprocessing pipeline (`artifacts/preprocessing_no_cibil_extended/pipeline.joblib`)
is loaded alongside the model, so `LoanExplainer` can accept **raw, human-readable
applicant fields** (annual income, loan amount, loan term, 4 asset values, education,
self-employed status — `RAW_INPUT_COLUMNS`, no `cibil_score`) and transform them
internally. What-If and Counterfactual deliberately operate in this raw space, since a
recommendation phrased as "increase `numeric__income_annum` by 1.3 scaled units" is
useless to a person. Global diagnostic plots (SHAP dependence, PDP, ICE) operate in the
model's native processed/scaled space, since they are aggregate views over many samples,
not a recommendation to one applicant. Every prediction/probability shown anywhere always
comes from a real call to the final model (never the unwrapped Random Forest alone) — SHAP
is the one necessary exception, since `TreeExplainer` only supports tree-based estimators;
for the current official model this isn't even an approximation, since Module 3's
calibration step selected the original, uncalibrated Random Forest as best, so the final
model *is* the Random Forest being explained.

### Pipeline steps

1. **Global explanations** (`global_explanations.py`, `plots.py`) — SHAP values on a
   200-sample background set rank every feature by mean |SHAP| (`rank_global_feature_importance`);
   `global_summary.png`, `beeswarm.png`, `shap_bar.png` (SHAP's own renderers) plus a
   project-styled `global_feature_importance.html` (Plotly); SHAP dependence plots and
   combined PDP+ICE plots (via `sklearn.inspection.partial_dependence`, `kind="both"`) for
   the top-3 ranked features.
2. **Local explanations** (`local_explanations.py`) — for one applicant: prediction,
   P(Approved)/P(Rejected), confidence, uncertainty score (reusing Module 4), a new
   **trust score** (mean of margin confidence and inverted composite uncertainty — a
   confidently-*looking* prediction whose trees actually disagree is still correctly
   penalized), and the full contribution table. SHAP values are computed for the
   "Rejected" class internally, then flipped to a **contribution-to-approval** sign
   convention (positive = helped get approved) before being shown to anyone — the natural
   direction for an applicant or reviewer, not the model's own class-1 convention.
3. **Counterfactual explanations** (`counterfactual.py`) — binary-searches, per actionable
   raw feature (income, loan amount, loan term, 4 asset values), the smallest change in
   the economically sensible direction (never "decrease your income") that lifts real
   P(Approved) above a target margin. If no single feature suffices within the configured
   bound, falls back to a combined two-feature search using the top-2 SHAP-prioritized
   levers. Every reported number comes from a real model call — the *direction* tried is
   domain common sense, but whether it actually helps, and by how much, is always verified.
4. **What-If simulation** (`what_if.py`) — a thin, stateless wrapper: given a baseline
   applicant and a dict of field overrides (income, loan amount, loan term, an asset
   value, education, self-employed status), recomputes prediction, probability, trust
   score, uncertainty, and SHAP values, and reports the deltas — cheap enough per call to
   sit behind a dashboard slider with no server-side session state.
5. **Feature interactions** (`interactions.py`) — SHAP interaction values (`shap_interaction_values`)
   on an 80-sample subset, ranked into the top-10 interacting feature pairs by mean
   absolute interaction strength (off-diagonal only — the diagonal is a main effect, not
   an interaction).
6. **Natural language** (`natural_language.py`) — deliberately **template-based, not
   LLM-generated**: every sentence is built from numbers already computed elsewhere, so
   the text can never assert a reason the underlying computation didn't actually find — a
   hallucinated reason would be a real compliance problem for a credit decision, not a
   cosmetic one.
7. **Reports** (`report.py`) — `global_feature_importance_*.csv`, `global_report_*.md`,
   `individual_report_*.md` (natural-language text + contribution table for each example
   applicant), `counterfactual_report_*.md`, `interactions_report_*.md`, plus
   `waterfall*.png`, `force_plot*.html` (SHAP's own renderers) and one comparative
   `decision_plot.html` (Plotly, cumulative SHAP path per applicant, project-styled since
   SHAP has no native interactive decision plot).

One implementation detail worth noting: the processed test CSV no longer carries raw
applicant values (already scaled/encoded), so local/counterfactual/what-if examples need
the raw fields reconstructed. `report.py` re-runs Module 1's load → clean → split (never
re-fits anything) with the same seed and config that built the processed data —
deterministic, so it reproduces the exact same rows in the exact same order (verified: max
absolute difference after re-transforming, `4.4e-16`, floating-point noise only).

### Result on the real dataset

Global ranking confirms the ablation study's finding from a different angle: with
`cibil_score` removed, the top-ranked features are all **engineered ratios** —
`debt_service_ratio`, `loan_to_income_ratio`, and `loan_term` dominate (mean |SHAP|
0.039, 0.030, 0.025), well ahead of any single raw asset/income column — and the top
interacting pair is `loan_to_income_ratio` × `debt_service_ratio` (mean |interaction|
0.016), which makes direct sense given `debt_service_ratio` is mathematically derived from
`loan_amount`, `loan_term`, and `income_annum`. Four illustrative applicants:

| Example | Prediction | P(Approved) | Trust score | Counterfactual finding |
|---|---|---|---|---|
| Most confidently approved | Approved | 100.0% | 1.00 | Already approved, no recourse needed |
| Most confidently rejected | Rejected | 24.0% | 0.38 | Decrease loan amount ~16% → P(Approved) = 56.7% |
| Most borderline (P=0.50) | Rejected | 50.0% | 0.00 | Increase loan term ~6% → P(Approved) = 56.3% |
| Least trusted | — | — | lowest | See `individual_report_no_cibil_extended.md` |

The borderline case's trust score of exactly 0.00 is a direct, correct consequence of the
trust-score formula: margin confidence is 0 at P=0.5 and composite uncertainty is at its
theoretical maximum there too — the model is telling the truth about not knowing.

### Configuration

Everything above is driven by
[`configs/xai_no_cibil_extended.yaml`](configs/xai_no_cibil_extended.yaml): background/PDP
sample sizes, counterfactual actionable features and search bounds, interaction sample
size, and how many example applicants get a full local report. As with Module 5, the
Pydantic schema lives in `loan_ai/utils/config.py` alongside every other module — no
separate `xai/config.py`, keeping the project's single config-file convention.

### Tests

35 unit tests (`tests/unit/xai/`), built against a small synthetic `LoanExplainer` (its own
fitted preprocessing pipeline + Random Forest, never the real dataset): raw→processed
transformation, SHAP local-accuracy (values sum exactly to the real predicted
probability), the trust-score formula, global ranking and PDP/ICE shapes, local
contribution sign conventions, the counterfactual binary search (including the
zero-value/typical-scale fallback and the loan-term floor), the what-if delta computation
and input validation, SHAP interaction-value symmetry, natural-language template branches
(approval/rejection/unachievable-recourse), and the raw-test-split reconstruction
technique (including its failure mode when the configs are mismatched).

---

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

---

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
