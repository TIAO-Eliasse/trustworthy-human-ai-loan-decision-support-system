"""Calibrator construction: Platt scaling (sigmoid) and isotonic regression.

Built around ``sklearn.frozen.FrozenEstimator``: the base model is already
fitted (on the training split, in Module 2) and must never be refit here.
``FrozenEstimator`` makes ``CalibratedClassifierCV.fit()`` a pure calibration
step — it fits only the sigmoid/isotonic transform on the calibration data,
never touching the underlying Random Forest.

``CALIBRATION_METHODS`` is a small registry rather than an if/else chain, so
adding a new method later (e.g. scikit-learn 1.8's ``"temperature"`` scaling)
is a one-line addition, not a code change to every call site.
"""

from __future__ import annotations

from typing import Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from loan_ai.utils.exceptions import CalibrationError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)

# Registry mapping a friendly method name to the sklearn `method` string.
# Extend this dict to support additional calibration methods without
# touching build_calibrator/fit_all_calibrators.
CALIBRATION_METHODS: dict[str, str] = {
    # Platt scaling: fits a 1D logistic regression on the base model's scores.
    "sigmoid": "sigmoid",
    # Non-parametric, monotonic step-function fit; more flexible, needs more data.
    "isotonic": "isotonic",
}


def build_calibrator(base_model: Any, method: str) -> CalibratedClassifierCV:
    """Build an unfitted calibrator wrapping an already-fitted base model.

    Args:
        base_model: The already-fitted classifier to calibrate (never refit).
        method: One of the keys in ``CALIBRATION_METHODS``.

    Returns:
        An unfitted ``CalibratedClassifierCV``, ready for ``.fit(X_cal, y_cal)``.

    Raises:
        CalibrationError: If ``method`` is not a recognized calibration method.
    """
    if method not in CALIBRATION_METHODS:
        raise CalibrationError(
            f"Unknown calibration method '{method}'. "
            f"Available: {sorted(CALIBRATION_METHODS)}"
        )
    return CalibratedClassifierCV(
        estimator=FrozenEstimator(base_model), method=CALIBRATION_METHODS[method]
    )


def fit_calibrator(base_model: Any, method: str, X_cal: Any, y_cal: Any) -> CalibratedClassifierCV:
    """Build and fit a single calibrator on the calibration split.

    Args:
        base_model: The already-fitted classifier to calibrate.
        method: One of the keys in ``CALIBRATION_METHODS``.
        X_cal: Calibration feature matrix (must be disjoint from the data
            ``base_model`` was trained on — the validation split, not train).
        y_cal: Calibration target vector.

    Returns:
        A fitted ``CalibratedClassifierCV``.

    Raises:
        CalibrationError: If fitting fails.
    """
    calibrator = build_calibrator(base_model, method)
    try:
        calibrator.fit(X_cal, y_cal)
    except ValueError as exc:
        raise CalibrationError(f"Failed to fit '{method}' calibrator: {exc}") from exc
    logger.info("Fitted '%s' calibrator on %d calibration samples", method, len(y_cal))
    return calibrator


def fit_all_calibrators(
    base_model: Any, methods: list[str], X_cal: Any, y_cal: Any
) -> dict[str, CalibratedClassifierCV]:
    """Fit every requested calibration method.

    Args:
        base_model: The already-fitted classifier to calibrate.
        methods: Method names (keys of ``CALIBRATION_METHODS``) to fit.
        X_cal: Calibration feature matrix.
        y_cal: Calibration target vector.

    Returns:
        Dict mapping method name to its fitted ``CalibratedClassifierCV``.
    """
    return {method: fit_calibrator(base_model, method, X_cal, y_cal) for method in methods}
