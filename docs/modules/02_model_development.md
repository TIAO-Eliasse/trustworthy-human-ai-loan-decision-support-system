[← Back to README](../../README.md)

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

