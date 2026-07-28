[← Back to README](../../README.md)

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

