"""CLI entry point for Module 2: Model Development (Random Forest).

Usage:
    python scripts/run_model_training.py [--config configs/model_training.yaml]

Requires Module 1 to have already been run (``scripts/run_data_engineering.py``),
since this reads ``data/processed/{train,val,test}.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loan_ai.training.train import run
from loan_ai.utils.exceptions import LoanAIError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)

_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "model_training.yaml"


def main() -> None:
    """Parse CLI arguments and run the Model Development pipeline."""
    parser = argparse.ArgumentParser(description="Run the Module 2 Model Development pipeline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_CONFIG,
        help="Path to the model training YAML configuration file.",
    )
    args = parser.parse_args()

    try:
        run(args.config)
    except LoanAIError as exc:
        logger.error("Model Development pipeline failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
