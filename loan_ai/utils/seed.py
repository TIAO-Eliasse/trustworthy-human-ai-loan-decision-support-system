"""Global random seed management for reproducibility."""

from __future__ import annotations

import random

import numpy as np

from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


def set_global_seed(seed: int) -> None:
    """Seed every RNG used across the pipeline (Python, NumPy).

    Args:
        seed: The seed value to apply everywhere.

    Note:
        Model-specific RNGs (e.g. a future XGBoost ``random_state``) must
        still be passed this same seed explicitly when the model is built,
        since they do not read from the global NumPy/``random`` state.
    """
    random.seed(seed)
    np.random.seed(seed)
    logger.info("Global random seed set to %d", seed)
