"""Shared Plotly figure-saving helper.

Used by every module that generates figures (``evaluation/plots.py``,
``calibration/plots.py``, ...) so the html+png saving convention lives in
exactly one place.
"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go

from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)

PLOTLY_TEMPLATE = "plotly_white"

_PNG_WIDTH = 1000
_PNG_HEIGHT = 650
_PNG_SCALE = 2


def save_figure(
    fig: go.Figure,
    output_dir: Path,
    filename: str,
    width: int = _PNG_WIDTH,
    height: int = _PNG_HEIGHT,
    scale: int = _PNG_SCALE,
) -> Path:
    """Save a Plotly figure as both interactive HTML and static PNG.

    PNG export (via kaleido) failures are logged as warnings, not fatal —
    the interactive HTML is still produced either way.

    Args:
        fig: The Plotly figure to save.
        output_dir: Destination directory (created if missing).
        filename: Base filename, without extension.
        width: PNG width in pixels.
        height: PNG height in pixels.
        scale: PNG resolution scale factor.

    Returns:
        Path to the saved ``.html`` file (the primary artifact).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    html_path = output_dir / f"{filename}.html"
    fig.write_html(html_path, include_plotlyjs="cdn")

    png_path = output_dir / f"{filename}.png"
    try:
        fig.write_image(png_path, width=width, height=height, scale=scale)
    except Exception as exc:  # kaleido/Chrome unavailable on this machine
        logger.warning("Could not export static PNG for %s: %s", filename, exc)

    logger.info("Saved figure: %s", html_path)
    return html_path
