[← Back to README](../../README.md)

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

