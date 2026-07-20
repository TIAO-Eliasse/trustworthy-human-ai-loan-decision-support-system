"""CLI entry point for Module 4: Uncertainty Estimation.

Usage:
    python scripts/run_uncertainty.py [--config configs/uncertainty.yaml]

Requires Module 3 to have already been run (``scripts/run_calibration.py``),
since this loads ``artifacts/calibration/best_calibrated_model.pkl`` and
``data/processed/{val,test}.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loan_ai.uncertainty.report import run_uncertainty_pipeline
from loan_ai.utils.config import load_uncertainty_config
from loan_ai.utils.exceptions import LoanAIError
from loan_ai.utils.logging import get_logger
from loan_ai.utils.seed import set_global_seed

logger = get_logger(__name__)

_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "uncertainty.yaml"


def main() -> None:
    """Parse CLI arguments and run the Uncertainty Estimation pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the Module 4 Uncertainty Estimation pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_CONFIG,
        help="Path to the uncertainty YAML configuration file.",
    )
    args = parser.parse_args()

    try:
        config = load_uncertainty_config(args.config)
        set_global_seed(config.seed)
        run_uncertainty_pipeline(config)
    except LoanAIError as exc:
        logger.error("Uncertainty Estimation pipeline failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
