# Module 7 — Tool Interfaces

Every tool subclasses `loan_ai.assistant.interfaces.Tool`:

```python
class Tool(ABC):
    name: str
    description: str

    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult: ...
```

`ToolResult` is the uniform output envelope every tool returns:

```python
@dataclass
class ToolResult:
    tool_name: str
    success: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
```

`run()` never raises: every tool wraps its computation in a shared `_run_safely` helper,
so a bad input (a missing field, an invalid override) degrades to `success=False` with a
readable `error`, never an unhandled exception reaching the conversation layer. `data` is
always JSON-serializable structured data, never free text — the response builder (or,
later, an LLM's function-calling layer) consumes it directly.

All tools take `raw_applicant: dict[str, Any]` (see
`loan_ai.xai.explainer.RAW_INPUT_COLUMNS`) as their primary argument.

---

## PredictionTool

- **Wraps**: Module 3's final calibrated model, via `LoanExplainer.explain()`.
- **Input**: `raw_applicant`.
- **Output `data`**: `prediction` (str), `proba_approve` (float), `proba_reject` (float), `confidence` (float).

## ExplainabilityTool

- **Wraps**: Module 6's local SHAP explanation, via `local_explanations.explain_local()`.
- **Input**: `raw_applicant`. Constructor also takes `top_k` (how many features per side).
- **Output `data`**: `prediction`, `proba_approve`, `top_positive_features` (list of
  `{feature, display_name, contribution_to_approval, processed_value}`),
  `top_negative_features` (same shape).

## CounterfactualTool

- **Wraps**: Module 6's minimal-change recourse search, via `counterfactual.generate_counterfactual()`.
- **Input**: `raw_applicant`. Constructor also takes a `CounterfactualConfig`.
- **Output `data`**: `already_approved` (bool), `original_proba_approve`,
  `target_proba_approve`, `single_feature_options` (list of
  `{features, display_names, directions, original_values, suggested_values, relative_change, resulting_proba_approve, achieved}`),
  `combined_option` (same shape or `None`).

## WhatIfTool

- **Wraps**: Module 6's what-if simulator, via `what_if.simulate()`.
- **Input**: `raw_applicant`, `overrides` (dict of raw field → new value).
- **Output `data`**: `overrides`, `baseline_proba_approve`, `modified_proba_approve`,
  `proba_approve_delta`, `trust_score_delta`, `uncertainty_score_delta`.
- Not reachable via a free-text question (see `tool_router.INTENT_TOOLS`) — invoked
  directly, e.g. from a dashboard "what-if" panel, via `AIDecisionAssistant.what_if()`.

## LoanPolicyTool

- **Wraps**: The new bank-policy engine, `business_rules.BusinessRulesEngine`.
- **Input**: `raw_applicant`. Constructor takes a `BusinessRulesEngine`.
- **Output `data`**: `evaluations` (list of
  `{name, description, metric, metric_value, operator, threshold, passed, severity}`),
  `all_passed` (bool), `blocking_failures` (list of policy names).

## RiskAnalysisTool

- **Wraps**: Module 4's uncertainty measures, via `LoanExplainer.explain()`.
- **Input**: `raw_applicant`.
- **Output `data`**: `uncertainty_score`, `entropy`, `voting_disagreement`, `risk_band`
  (`"very low"` | `"low"` | `"moderate"` | `"high"`, higher = riskier).

## TrustScoreTool

- **Wraps**: Module 6's composite trust score, via `LoanExplainer.explain()`.
- **Input**: `raw_applicant`.
- **Output `data`**: `trust_score` (float, `[0, 1]`), `trust_band` (qualitative descriptor).

## HumanRoutingTool

- **Wraps**: Module 5's expected-cost + business-rule routing decision, via
  `human_ai.decision_policy.make_routing_decisions()`.
- **Input**: `raw_applicant`. Constructor takes `CostModelConfig`,
  `BusinessRulesConfig` (Module 5's routing rules), a precomputed `exposure_threshold`,
  and a precomputed global test-set `ece` (both computed once when the assistant is
  built, not per request — see `assistant.py`).
- **Output `data`**: `decision_state` (one of Automatic Approval / Automatic Rejection /
  Human Review / Senior Expert Review), `cost_minimizing_action`, `min_expected_cost`,
  `triggered_business_rules` (list of rule names).

---

## Adding a new tool

1. Subclass `Tool` in `tools.py`, set `name`/`description`, implement `run()` by calling
   an existing Module 3–6 function (never new decision logic inline).
2. Register it in `assistant.py`'s `tools` dict in `AIDecisionAssistant.from_config`.
3. Map it to one or more `Intent` values in `tool_router.INTENT_TOOLS`, or leave it
   unmapped for direct invocation only (like `WhatIfTool`).

No other file needs to change.
