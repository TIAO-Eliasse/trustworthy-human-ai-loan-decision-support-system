"""CLI entry point for Module 3: Probability Calibration.

Usage:
    python scripts/run_calibration.py [--config configs/calibration.yaml]

Requires Module 2 to have already been run (``scripts/run_model_training.py``),
since this loads ``artifacts/models/baseline_random_forest.pkl`` and
``data/processed/{val,test}.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loan_ai.calibration.evaluation import run_calibration_pipeline
from loan_ai.utils.config import load_calibration_config
from loan_ai.utils.exceptions import LoanAIError
from loan_ai.utils.logging import get_logger
from loan_ai.utils.seed import set_global_seed

logger = get_logger(__name__)

_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "calibration.yaml"


def main() -> None:
    """Parse CLI arguments and run the Probability Calibration pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the Module 3 Probability Calibration pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_CONFIG,
        help="Path to the calibration YAML configuration file.",
    )
    args = parser.parse_args()

    try:
        config = load_calibration_config(args.config)
        set_global_seed(config.seed)
        run_calibration_pipeline(config)
    except LoanAIError as exc:
        logger.error("Probability Calibration pipeline failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
