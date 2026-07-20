"""Step 4: response templates.

Pure functions: ``dict[str, ToolResult]`` in, a Markdown-friendly string
out. Every sentence is built from a number already present in some tool's
``data`` -- no template asserts anything a tool didn't actually compute.
This entire file is what a future LLM provider replaces (see
``interfaces.LLMInterface``); until then, it is the only source of the
assistant's natural-language output.
"""

from __future__ import annotations

from typing import Any

from loan_ai.assistant.interfaces import ToolResult

_MISSING_DATA_TEXT = "I don't have enough information to answer that for this applicant."


def _data(tool_results: dict[str, ToolResult], name: str) -> dict[str, Any] | None:
    result = tool_results.get(name)
    if result is None or not result.success:
        return None
    return result.data


def _fmt_pct(value: float) -> str:
    return f"{value:.1%}"


def _fmt_feature_list(features: list[dict[str, Any]]) -> str:
    names = [f["display_name"] for f in features]
    if not names:
        return "no single feature standing out"
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _fmt_counterfactual(cf_data: dict[str, Any] | None) -> str:
    if cf_data is None:
        return ""
    if cf_data["already_approved"]:
        return ""
    achieved = [o for o in cf_data["single_feature_options"] if o["achieved"]]
    if achieved:
        best = achieved[0]
        direction = best["directions"][0]
        name = best["display_names"][0]
        change = best["relative_change"]
        proba = best["resulting_proba_approve"]
        return (
            f" The clearest path to approval is to {direction} **{name}** by roughly "
            f"{change:.0%}, which would raise the approval probability to {_fmt_pct(proba)}."
        )
    combined = cf_data.get("combined_option")
    if combined and combined["achieved"]:
        pairs = zip(combined["directions"], combined["display_names"], strict=True)
        parts = ", ".join(f"{d} {n}" for d, n in pairs)
        return f" Combining changes to {parts} would be needed to reach approval."
    return " No combination of the currently actionable fields was found to flip this decision."


def why_rejected(tool_results: dict[str, ToolResult]) -> str:
    prediction = _data(tool_results, "prediction")
    explainability = _data(tool_results, "explainability")
    if prediction is None:
        return _MISSING_DATA_TEXT
    if prediction["prediction"] != "Rejected":
        return (
            f"This application was actually **{prediction['prediction']}**, not rejected "
            f"(P(Approved) = {_fmt_pct(prediction['proba_approve'])})."
        )
    text = f"The application was rejected (P(Rejected) = {_fmt_pct(prediction['proba_reject'])})."
    if explainability is not None:
        risk_factors = _fmt_feature_list(explainability["top_negative_features"])
        text += f" The main risk factors were {risk_factors}."
    text += _fmt_counterfactual(_data(tool_results, "counterfactual"))
    return text


def why_approved(tool_results: dict[str, ToolResult]) -> str:
    prediction = _data(tool_results, "prediction")
    explainability = _data(tool_results, "explainability")
    if prediction is None:
        return _MISSING_DATA_TEXT
    if prediction["prediction"] != "Approved":
        return (
            f"This application was actually **{prediction['prediction']}**, not approved "
            f"(P(Rejected) = {_fmt_pct(prediction['proba_reject'])})."
        )
    text = f"The application was approved (P(Approved) = {_fmt_pct(prediction['proba_approve'])})."
    if explainability is not None:
        factors = _fmt_feature_list(explainability["top_positive_features"])
        text += f" The main contributing factors were {factors}."
    return text


def top_features(tool_results: dict[str, ToolResult]) -> str:
    explainability = _data(tool_results, "explainability")
    if explainability is None:
        return _MISSING_DATA_TEXT
    positive = _fmt_feature_list(explainability["top_positive_features"])
    negative = _fmt_feature_list(explainability["top_negative_features"])
    return (
        f"Working in the applicant's favor: {positive}. "
        f"Working against the applicant: {negative}."
    )


def confidence_score(tool_results: dict[str, ToolResult]) -> str:
    prediction = _data(tool_results, "prediction")
    if prediction is None:
        return _MISSING_DATA_TEXT
    return (
        f"The model's confidence in its **{prediction['prediction']}** prediction is "
        f"{_fmt_pct(prediction['confidence'])}."
    )


def uncertainty_score(tool_results: dict[str, ToolResult]) -> str:
    risk = _data(tool_results, "risk_analysis")
    if risk is None:
        return _MISSING_DATA_TEXT
    return (
        f"The composite uncertainty score is {risk['uncertainty_score']:.2f} "
        f"(risk band: {risk['risk_band']}), driven by a predictive entropy of "
        f"{risk['entropy']:.2f} and a Random Forest tree-disagreement of "
        f"{risk['voting_disagreement']:.2f}."
    )


def trust_score(tool_results: dict[str, ToolResult]) -> str:
    trust = _data(tool_results, "trust_score")
    if trust is None:
        return _MISSING_DATA_TEXT
    return (
        f"The model's trust score for this applicant is "
        f"{trust['trust_score']:.2f} ({trust['trust_band']})."
    )


def why_human_review(tool_results: dict[str, ToolResult]) -> str:
    routing = _data(tool_results, "human_routing")
    if routing is None:
        return _MISSING_DATA_TEXT
    state = routing["decision_state"]
    if state in ("Automatic Approval", "Automatic Rejection"):
        return (
            f"This application was **not** sent to a human -- it was routed to "
            f"**{state}**, since the expected cost of an automatic decision was lowest."
        )
    triggered = routing["triggered_business_rules"]
    reason = (
        f"the following safety rule(s): {', '.join(triggered)}"
        if triggered
        else "the expected cost of a review being lower than an automatic decision"
    )
    return f"This application was routed to **{state}**, triggered by {reason}."


def improvement_suggestions(tool_results: dict[str, ToolResult]) -> str:
    cf_data = _data(tool_results, "counterfactual")
    if cf_data is None:
        return _MISSING_DATA_TEXT
    if cf_data["already_approved"]:
        return "This application is already approved with a healthy margin -- no changes needed."
    suggestion = _fmt_counterfactual(cf_data)
    if not suggestion:
        return "No actionable change within a reasonable range was found to improve this case."
    return "Here is what could improve this applicant's approval odds:" + suggestion


def risk_analysis(tool_results: dict[str, ToolResult]) -> str:
    return uncertainty_score(tool_results)


def loan_policy_check(tool_results: dict[str, ToolResult]) -> str:
    policy = _data(tool_results, "loan_policy")
    if policy is None:
        return _MISSING_DATA_TEXT
    if policy["all_passed"]:
        return "This application satisfies every configured bank policy."
    failed = [e["name"] for e in policy["evaluations"] if not e["passed"]]
    blocking = policy["blocking_failures"]
    text = f"This application fails the following policy check(s): {', '.join(failed)}."
    if blocking:
        text += f" Of these, {', '.join(blocking)} are blocking policies."
    return text


def summarize_decision(tool_results: dict[str, ToolResult]) -> str:
    prediction = _data(tool_results, "prediction")
    if prediction is None:
        return _MISSING_DATA_TEXT
    parts = [
        f"**Decision**: {prediction['prediction']} "
        f"(P(Approved) = {_fmt_pct(prediction['proba_approve'])}, "
        f"confidence = {_fmt_pct(prediction['confidence'])})."
    ]
    explainability = _data(tool_results, "explainability")
    if explainability is not None:
        approved = prediction["prediction"] == "Approved"
        key = "top_positive_features" if approved else "top_negative_features"
        parts.append(f"Main drivers: {_fmt_feature_list(explainability[key])}.")
    trust = _data(tool_results, "trust_score")
    if trust is not None:
        parts.append(f"Trust score: {trust['trust_score']:.2f} ({trust['trust_band']}).")
    routing = _data(tool_results, "human_routing")
    if routing is not None:
        parts.append(f"Routing: {routing['decision_state']}.")
    return " ".join(parts)


def unknown(_tool_results: dict[str, ToolResult]) -> str:
    return (
        "I'm not sure how to answer that yet. Try asking why the application was "
        "approved or rejected, which features mattered most, the confidence/uncertainty/"
        "trust score, why it was sent to a human, what could be improved, or for a summary."
    )
