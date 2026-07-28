[← Back to README](../../README.md)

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

