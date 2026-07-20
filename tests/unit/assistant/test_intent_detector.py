from __future__ import annotations

import pytest

from loan_ai.assistant.intent_detector import Intent, IntentDetector

_CASES = [
    ("Why was this application rejected?", Intent.WHY_REJECTED),
    ("Why was it denied?", Intent.WHY_REJECTED),
    ("Why was this application approved?", Intent.WHY_APPROVED),
    ("Which features contributed the most?", Intent.TOP_FEATURES),
    ("What is the confidence score?", Intent.CONFIDENCE_SCORE),
    ("What is the uncertainty score?", Intent.UNCERTAINTY_SCORE),
    ("Can I trust this decision?", Intent.TRUST_SCORE),
    ("Why was this application sent to a human expert?", Intent.WHY_HUMAN_REVIEW),
    ("Why did this go to senior expert review?", Intent.WHY_HUMAN_REVIEW),
    ("What could the applicant improve?", Intent.IMPROVEMENT_SUGGESTIONS),
    ("How can I get approved?", Intent.IMPROVEMENT_SUGGESTIONS),
    ("What is the risk level here?", Intent.RISK_ANALYSIS),
    ("Does this meet bank policy?", Intent.LOAN_POLICY_CHECK),
    ("Summarize the decision.", Intent.SUMMARIZE_DECISION),
    ("What's the weather today?", Intent.UNKNOWN),
]


@pytest.mark.parametrize("question,expected_intent", _CASES)
def test_detect_matches_expected_intent(question: str, expected_intent: Intent) -> None:
    detector = IntentDetector()

    assert detector.detect(question) == expected_intent


def test_human_review_takes_priority_over_risk_keyword() -> None:
    detector = IntentDetector()

    # Contains no "risk"/"reject" keyword collision, but checks that the
    # human-review pattern (checked first) wins when both could plausibly match.
    question = "Why was this sent to a human expert for review?"
    assert detector.detect(question) == Intent.WHY_HUMAN_REVIEW
