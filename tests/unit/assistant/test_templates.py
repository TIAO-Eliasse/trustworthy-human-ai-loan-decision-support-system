from __future__ import annotations

from loan_ai.assistant import templates
from loan_ai.assistant.interfaces import ToolResult

_POSITIVE_FEATURES = [{"display_name": "annual income", "contribution_to_approval": 0.4}]
_NEGATIVE_FEATURES = [{"display_name": "loan amount", "contribution_to_approval": -0.3}]


def _tr(name: str, data: dict) -> ToolResult:
    return ToolResult(tool_name=name, success=True, data=data)


def _prediction_data(prediction: str, proba_approve: float, confidence: float) -> dict:
    return {
        "prediction": prediction,
        "proba_approve": proba_approve,
        "proba_reject": 1 - proba_approve,
        "confidence": confidence,
    }


def test_why_rejected_missing_prediction_data_returns_fallback() -> None:
    text = templates.why_rejected({})

    assert text == templates._MISSING_DATA_TEXT


def test_why_rejected_but_actually_approved_notes_the_mismatch() -> None:
    tool_results = {
        "prediction": _tr("prediction", _prediction_data("Approved", 0.9, 0.9)),
    }

    text = templates.why_rejected(tool_results)

    assert "actually **Approved**" in text


def test_why_rejected_includes_risk_factors_and_counterfactual() -> None:
    tool_results = {
        "prediction": _tr("prediction", _prediction_data("Rejected", 0.2, 0.8)),
        "explainability": _tr(
            "explainability",
            {
                "prediction": "Rejected",
                "proba_approve": 0.2,
                "top_positive_features": [],
                "top_negative_features": _NEGATIVE_FEATURES,
            },
        ),
        "counterfactual": _tr(
            "counterfactual",
            {
                "already_approved": False,
                "single_feature_options": [
                    {
                        "achieved": True,
                        "directions": ["decrease"],
                        "display_names": ["loan amount"],
                        "relative_change": 0.15,
                        "resulting_proba_approve": 0.6,
                    }
                ],
                "combined_option": None,
            },
        ),
    }

    text = templates.why_rejected(tool_results)

    assert "rejected" in text
    assert "loan amount" in text
    assert "decrease" in text


def test_why_approved_but_actually_rejected_notes_the_mismatch() -> None:
    tool_results = {
        "prediction": _tr("prediction", _prediction_data("Rejected", 0.1, 0.9)),
    }

    text = templates.why_approved(tool_results)

    assert "actually **Rejected**" in text


def test_top_features_lists_both_directions() -> None:
    tool_results = {
        "explainability": _tr(
            "explainability",
            {
                "top_positive_features": _POSITIVE_FEATURES,
                "top_negative_features": _NEGATIVE_FEATURES,
            },
        )
    }

    text = templates.top_features(tool_results)

    assert "annual income" in text
    assert "loan amount" in text


def test_confidence_score_text() -> None:
    tool_results = {
        "prediction": _tr("prediction", _prediction_data("Approved", 0.83, 0.83)),
    }

    text = templates.confidence_score(tool_results)

    assert "83.0%" in text


def test_uncertainty_score_text() -> None:
    tool_results = {
        "risk_analysis": _tr(
            "risk_analysis",
            {
                "uncertainty_score": 0.74,
                "entropy": 0.54,
                "voting_disagreement": 0.23,
                "risk_band": "high",
            },
        )
    }

    text = templates.uncertainty_score(tool_results)

    assert "0.74" in text
    assert "high" in text


def test_why_human_review_automatic_state_says_not_sent() -> None:
    tool_results = {
        "human_routing": _tr(
            "human_routing",
            {
                "decision_state": "Automatic Approval",
                "cost_minimizing_action": "approve",
                "min_expected_cost": 0.01,
                "triggered_business_rules": [],
            },
        )
    }

    text = templates.why_human_review(tool_results)

    assert "not** sent to a human" in text


def test_why_human_review_lists_triggered_rules() -> None:
    tool_results = {
        "human_routing": _tr(
            "human_routing",
            {
                "decision_state": "Human Review",
                "cost_minimizing_action": "human",
                "min_expected_cost": 0.3,
                "triggered_business_rules": ["uncertainty_ceiling"],
            },
        )
    }

    text = templates.why_human_review(tool_results)

    assert "uncertainty_ceiling" in text


def test_improvement_suggestions_already_approved() -> None:
    tool_results = {
        "counterfactual": _tr(
            "counterfactual",
            {"already_approved": True, "single_feature_options": [], "combined_option": None},
        )
    }

    text = templates.improvement_suggestions(tool_results)

    assert "no changes needed" in text


def test_loan_policy_check_all_passed() -> None:
    tool_results = {
        "loan_policy": _tr(
            "loan_policy", {"evaluations": [], "all_passed": True, "blocking_failures": []}
        )
    }

    text = templates.loan_policy_check(tool_results)

    assert "satisfies every configured bank policy" in text


def test_loan_policy_check_reports_failures() -> None:
    tool_results = {
        "loan_policy": _tr(
            "loan_policy",
            {
                "evaluations": [{"name": "Minimum annual income", "passed": False}],
                "all_passed": False,
                "blocking_failures": ["Minimum annual income"],
            },
        )
    }

    text = templates.loan_policy_check(tool_results)

    assert "Minimum annual income" in text
    assert "blocking" in text


def test_summarize_decision_combines_all_available_tools() -> None:
    tool_results = {
        "prediction": _tr("prediction", _prediction_data("Approved", 0.9, 0.9)),
        "explainability": _tr(
            "explainability",
            {
                "prediction": "Approved",
                "proba_approve": 0.9,
                "top_positive_features": _POSITIVE_FEATURES,
                "top_negative_features": [],
            },
        ),
        "trust_score": _tr("trust_score", {"trust_score": 0.8, "trust_band": "high"}),
        "human_routing": _tr(
            "human_routing",
            {
                "decision_state": "Automatic Approval",
                "cost_minimizing_action": "approve",
                "min_expected_cost": 0.01,
                "triggered_business_rules": [],
            },
        ),
    }

    text = templates.summarize_decision(tool_results)

    assert "Approved" in text
    assert "annual income" in text
    assert "0.80" in text
    assert "Automatic Approval" in text


def test_unknown_template_gives_guidance() -> None:
    text = templates.unknown({})

    assert "not sure" in text
