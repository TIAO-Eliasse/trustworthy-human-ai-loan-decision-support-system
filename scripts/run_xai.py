"""CLI entry point for Module 6: Explainable AI.

Usage:
    python scripts/run_xai.py [--config configs/xai_no_cibil_extended.yaml]

Requires Modules 1 and 3 to have already run: reads the fitted
preprocessing pipeline + target encoder (Module 1) and the final
calibrated model (Module 3). Defaults to the official Stage B
no-cibil_score model (see README's "Official model decision" callout).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loan_ai.utils.config import load_xai_config
from loan_ai.utils.exceptions import LoanAIError
from loan_ai.utils.logging import get_logger
from loan_ai.utils.seed import set_global_seed
from loan_ai.xai.report import run_xai_pipeline

logger = get_logger(__name__)

_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "xai_no_cibil_extended.yaml"


def main() -> None:
    """Parse CLI arguments and run the Explainable AI pipeline."""
    parser = argparse.ArgumentParser(description="Run the Module 6 Explainable AI pipeline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_CONFIG,
        help="Path to the XAI YAML configuration file.",
    )
    args = parser.parse_args()

    try:
        config = load_xai_config(args.config)
        set_global_seed(config.seed)
        run_xai_pipeline(config)
    except LoanAIError as exc:
        logger.error("Explainable AI pipeline failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
