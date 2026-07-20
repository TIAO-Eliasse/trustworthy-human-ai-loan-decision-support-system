from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator

from loan_ai.uncertainty.variance import (
    MAX_UNIT_VARIANCE,
    compute_ensemble_measures,
    compute_prediction_variance,
    compute_voting_variance,
    extract_random_forest,
)
from loan_ai.utils.exceptions import CalibrationError


@pytest.fixture
def fitted_rf_and_data() -> tuple[RandomForestClassifier, pd.DataFrame]:
    X, y = make_classification(n_samples=200, n_features=6, weights=[0.6, 0.4], random_state=0)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    rf = RandomForestClassifier(n_estimators=25, random_state=0).fit(df, y)
    return rf, df


def test_extract_random_forest_passthrough(fitted_rf_and_data) -> None:
    rf, _ = fitted_rf_and_data

    assert extract_random_forest(rf) is rf


def test_extract_random_forest_unwraps_calibrated_classifier(fitted_rf_and_data) -> None:
    rf, X = fitted_rf_and_data
    calibrated = CalibratedClassifierCV(estimator=FrozenEstimator(rf), method="sigmoid")
    calibrated.fit(X, rf.predict(X))

    extracted = extract_random_forest(calibrated)

    assert extracted is rf


def test_extract_random_forest_raises_for_unrelated_object() -> None:
    with pytest.raises(CalibrationError):
        extract_random_forest(object())


def test_compute_ensemble_measures_shapes_and_bounds(fitted_rf_and_data) -> None:
    rf, X = fitted_rf_and_data

    measures = compute_ensemble_measures(rf, X)

    for key in ("voting_variance", "prediction_variance"):
        assert measures[key].shape == (len(X),)
        assert (measures[key] >= 0).all()
        assert (measures[key] <= MAX_UNIT_VARIANCE + 1e-9).all()

    # voting_disagreement = min(p, 1-p) has a wider theoretical range than the
    # Bernoulli variance p*(1-p): it reaches 0.5 (not 0.25) when trees split
    # exactly 50/50.
    assert measures["voting_disagreement"].shape == (len(X),)
    assert (measures["voting_disagreement"] >= 0).all()
    assert (measures["voting_disagreement"] <= 0.5 + 1e-9).all()


def test_voting_variance_low_on_average_for_well_separated_data() -> None:
    # A trivially separable dataset -> most trees should agree on most samples,
    # though a few genuinely boundary-ish points can still split trees even
    # with a large class_sep, so we check the typical case (median), not the max.
    X, y = make_classification(
        n_samples=200, n_features=4, n_informative=4, n_redundant=0, class_sep=5.0, random_state=0
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(4)])
    rf = RandomForestClassifier(n_estimators=25, random_state=0).fit(df, y)

    voting_variance = compute_voting_variance(rf, df)

    assert np.median(voting_variance) < 0.01  # near-unanimous for the typical sample


def test_prediction_variance_matches_manual_computation(fitted_rf_and_data) -> None:
    rf, X = fitted_rf_and_data
    positive_index = list(rf.classes_).index(1)
    per_tree = np.stack([tree.predict_proba(X)[:, positive_index] for tree in rf.estimators_])
    expected = per_tree.var(axis=0)

    prediction_variance = compute_prediction_variance(rf, X)

    assert prediction_variance == pytest.approx(expected)
