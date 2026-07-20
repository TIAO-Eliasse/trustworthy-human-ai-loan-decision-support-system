from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from loan_ai.calibration.calibrator import (
    CALIBRATION_METHODS,
    build_calibrator,
    fit_all_calibrators,
    fit_calibrator,
)
from loan_ai.utils.exceptions import CalibrationError


@pytest.fixture
def fitted_base_model() -> tuple[RandomForestClassifier, np.ndarray, np.ndarray]:
    X, y = make_classification(n_samples=300, n_features=6, weights=[0.6, 0.4], random_state=0)
    model = RandomForestClassifier(n_estimators=15, random_state=0).fit(X[:150], y[:150])
    return model, X[150:], y[150:]


def test_calibration_methods_registry_has_sigmoid_and_isotonic() -> None:
    assert "sigmoid" in CALIBRATION_METHODS
    assert "isotonic" in CALIBRATION_METHODS


def test_build_calibrator_unknown_method_raises(fitted_base_model) -> None:
    model, _, _ = fitted_base_model
    with pytest.raises(CalibrationError):
        build_calibrator(model, "not_a_real_method")


def test_fit_calibrator_does_not_refit_base_model(fitted_base_model) -> None:
    model, X_cal, y_cal = fitted_base_model
    original_estimators = model.estimators_

    fit_calibrator(model, "sigmoid", X_cal, y_cal)

    # FrozenEstimator must guarantee the base model's fitted state is untouched.
    assert model.estimators_ is original_estimators


def test_fit_calibrator_sigmoid_and_isotonic_produce_valid_probabilities(fitted_base_model) -> None:
    model, X_cal, y_cal = fitted_base_model

    sigmoid_calibrator = fit_calibrator(model, "sigmoid", X_cal, y_cal)
    isotonic_calibrator = fit_calibrator(model, "isotonic", X_cal, y_cal)

    for calibrator in (sigmoid_calibrator, isotonic_calibrator):
        proba = calibrator.predict_proba(X_cal)
        assert proba.shape == (len(X_cal), 2)
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert (proba >= 0).all() and (proba <= 1).all()


def test_fit_all_calibrators_returns_one_per_method(fitted_base_model) -> None:
    model, X_cal, y_cal = fitted_base_model

    calibrators = fit_all_calibrators(model, ["sigmoid", "isotonic"], X_cal, y_cal)

    assert set(calibrators.keys()) == {"sigmoid", "isotonic"}
