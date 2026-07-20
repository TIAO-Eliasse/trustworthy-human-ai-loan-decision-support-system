"""CLI entry point for Module 5: Human-AI Collaboration.

Usage:
    python scripts/run_human_ai.py [--config configs/human_ai_no_cibil_extended.yaml]

Requires Module 3 (calibration) to have already been run for the target
model, since this loads its ``best_calibrated_model.pkl`` and the matching
``data/processed*/{val,test}.csv``. Defaults to the official Stage B
no-cibil_score model (see README's "Official model decision" callout).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loan_ai.human_ai.report import run_human_ai_pipeline
from loan_ai.utils.config import load_human_ai_config
from loan_ai.utils.exceptions import LoanAIError
from loan_ai.utils.logging import get_logger
from loan_ai.utils.seed import set_global_seed

logger = get_logger(__name__)

_DEFAULT_CONFIG = (
    Path(__file__).resolve().parent.parent / "configs" / "human_ai_no_cibil_extended.yaml"
)


def main() -> None:
    """Parse CLI arguments and run the Human-AI Collaboration pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the Module 5 Human-AI Collaboration pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_CONFIG,
        help="Path to the human-AI collaboration YAML configuration file.",
    )
    args = parser.parse_args()

    try:
        config = load_human_ai_config(args.config)
        set_global_seed(config.seed)
        run_human_ai_pipeline(config)
    except LoanAIError as exc:
        logger.error("Human-AI Collaboration pipeline failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
