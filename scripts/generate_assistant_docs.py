"""Generates docs/conversation_examples.md from real runs of the built
AI Decision Assistant against real test-set applicants (never fabricated
Q&A pairs) -- see README's house style on distinguishing synthetic
illustrations from real system output.

Usage:
    python scripts/generate_assistant_docs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


from loan_ai.assistant.assistant import AIDecisionAssistant
from loan_ai.utils.config import load_assistant_config, load_xai_config
from loan_ai.utils.logging import get_logger
from loan_ai.xai.explainer import RAW_INPUT_COLUMNS
from loan_ai.xai.report import load_test_data

logger = get_logger(__name__)

_QUESTIONS = [
    "Why was this application rejected?",
    "Why was this application approved?",
    "Which features contributed the most?",
    "What is the confidence score?",
    "What is the uncertainty score?",
    "What is the trust score?",
    "Why was this application sent to a human expert?",
    "What could the applicant improve?",
    "Does this application satisfy bank policy?",
    "Summarize the decision.",
]

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_OUTPUT_PATH = _PROJECT_ROOT / "docs" / "conversation_examples.md"


def main() -> None:
    assistant_config = load_assistant_config(_PROJECT_ROOT / "configs" / "assistant_config.yaml")
    assistant = AIDecisionAssistant.from_config(assistant_config)

    xai_config = load_xai_config(assistant_config.resolve(assistant_config.xai_config_path))
    _, raw_test_df = load_test_data(xai_config)

    outputs = assistant.explainer.explain(raw_test_df[RAW_INPUT_COLUMNS])
    proba_reject = outputs.proba_reject
    example_indices = {
        "A confidently approved applicant": int((proba_reject).argmin()),
        "A confidently rejected applicant": int((proba_reject).argmax()),
        "A borderline applicant": int(abs(proba_reject - 0.5).argmin()),
    }

    lines = [
        "# Module 7 -- Conversation Examples",
        "",
        "Generated from real runs of `AIDecisionAssistant` against real applicants from the",
        "official Stage B test set (`scripts/generate_assistant_docs.py`) -- every answer below",
        "is genuine system output, not a hand-written illustration.",
        "",
    ]

    for label, idx in example_indices.items():
        raw_applicant = raw_test_df.iloc[idx][RAW_INPUT_COLUMNS].to_dict()
        session_id = f"doc-example-{idx}"
        lines.append(f"## {label} (test row {idx})")
        lines.append("")
        lines.append("Applicant record:")
        lines.append("")
        lines.append("```")
        for key, value in raw_applicant.items():
            lines.append(f"{key}: {value}")
        lines.append("```")
        lines.append("")

        first = True
        for question in _QUESTIONS:
            if first:
                response = assistant.ask(session_id, question, raw_applicant=raw_applicant)
                first = False
            else:
                response = assistant.ask(session_id, question)
            lines.append(f"**Q ({response.intent.value}):** {question}")
            lines.append("")
            lines.append(f"**A:** {response.text}")
            lines.append("")

    _OUTPUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved conversation examples to %s", _OUTPUT_PATH)


if __name__ == "__main__":
    main()
