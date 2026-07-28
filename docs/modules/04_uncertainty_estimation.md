[← Back to README](../../README.md)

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

