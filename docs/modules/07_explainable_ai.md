[← Back to README](../../README.md)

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

