"""Step 3: question processing -- rule-based intent detection.

Deliberately simple keyword/regex matching, not a classifier: this is the
component most likely to be replaced or augmented by an LLM later (natural
language understanding is exactly what LLMs are good at), so it is kept as
small and isolated as possible. Every other component depends only on the
resulting :class:`Intent` value, never on how it was derived -- swapping
this file for an LLM-backed classifier later touches nothing else.
"""

from __future__ import annotations

import re
from enum import Enum


class Intent(str, Enum):
    WHY_REJECTED = "why_rejected"
    WHY_APPROVED = "why_approved"
    TOP_FEATURES = "top_features"
    CONFIDENCE_SCORE = "confidence_score"
    UNCERTAINTY_SCORE = "uncertainty_score"
    TRUST_SCORE = "trust_score"
    WHY_HUMAN_REVIEW = "why_human_review"
    IMPROVEMENT_SUGGESTIONS = "improvement_suggestions"
    RISK_ANALYSIS = "risk_analysis"
    LOAN_POLICY_CHECK = "loan_policy_check"
    SUMMARIZE_DECISION = "summarize_decision"
    UNKNOWN = "unknown"


# Checked in order; the first matching pattern wins. More specific intents
# (e.g. WHY_HUMAN_REVIEW) are listed before more generic ones (RISK_ANALYSIS)
# that could otherwise false-positive on an overlapping keyword.
_PATTERNS: list[tuple[Intent, re.Pattern[str]]] = [
    (
        Intent.WHY_HUMAN_REVIEW,
        re.compile(r"human (expert|review)|senior expert|sent to a human", re.I),
    ),
    (Intent.WHY_REJECTED, re.compile(r"why.*(reject|den(y|ied))|reason.*reject", re.I)),
    (Intent.WHY_APPROVED, re.compile(r"why.*approv", re.I)),
    (
        Intent.TOP_FEATURES,
        re.compile(r"top feature|which feature|most important|contribut", re.I),
    ),
    (
        Intent.IMPROVEMENT_SUGGESTIONS,
        re.compile(r"improve|what (could|should).*(do|change)|how can.*approv", re.I),
    ),
    (Intent.CONFIDENCE_SCORE, re.compile(r"confiden", re.I)),
    (Intent.TRUST_SCORE, re.compile(r"trust", re.I)),
    (Intent.UNCERTAINTY_SCORE, re.compile(r"uncertain", re.I)),
    (Intent.LOAN_POLICY_CHECK, re.compile(r"polic(y|ies)", re.I)),
    (Intent.RISK_ANALYSIS, re.compile(r"risk", re.I)),
    (Intent.SUMMARIZE_DECISION, re.compile(r"summar", re.I)),
]


class IntentDetector:
    """Matches a free-text question to one of the fixed :class:`Intent` values."""

    def detect(self, question: str) -> Intent:
        """Classify a user question.

        Args:
            question: The raw user message.

        Returns:
            The first matching :class:`Intent`, or :data:`Intent.UNKNOWN` if none match.
        """
        for intent, pattern in _PATTERNS:
            if pattern.search(question):
                return intent
        return Intent.UNKNOWN
