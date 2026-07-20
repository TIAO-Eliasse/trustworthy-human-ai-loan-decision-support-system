"""Small shared I/O helpers (JSON persistence)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


def save_json(data: Any, path: str | Path) -> None:
    """Serialize ``data`` to a JSON file, creating parent directories as needed.

    Args:
        data: JSON-serializable data (non-serializable values are coerced
            with ``str()`` via ``default=str``, e.g. numpy scalars, Path objects).
        path: Destination file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
    logger.info("Saved JSON report to %s", path)


def load_json(path: str | Path) -> Any:
    """Load and parse a JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        The parsed JSON content.
    """
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)
