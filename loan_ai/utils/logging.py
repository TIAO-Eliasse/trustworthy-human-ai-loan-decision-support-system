"""Centralized logging configuration.

Every module in loan_ai obtains its logger through :func:`get_logger` instead
of calling ``print`` or configuring ``logging`` locally, so log format/level
is controlled from a single place and stays consistent across the pipeline.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_CONFIGURED = False
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: int = logging.INFO, log_file: Path | None = None) -> None:
    """Configure the root logger once for the whole process.

    Args:
        level: Minimum severity level to emit (e.g. ``logging.INFO``).
        log_file: Optional path to also write logs to a file, in addition
            to stderr. Parent directories are created if missing.

    This is idempotent: calling it multiple times will not duplicate handlers.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    handlers: list[logging.Handler] = [logging.StreamHandler(stream=sys.stderr)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format=_LOG_FORMAT,
        datefmt=_DATE_FORMAT,
        handlers=handlers,
    )
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger, configuring logging on first use.

    Args:
        name: Usually ``__name__`` of the calling module.

    Returns:
        A configured :class:`logging.Logger` instance.
    """
    if not _CONFIGURED:
        configure_logging()
    return logging.getLogger(name)
