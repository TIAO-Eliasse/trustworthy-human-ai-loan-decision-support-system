from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from loan_ai.models.predictor import Predictor
from loan_ai.utils.exceptions import InferenceError


class _FakeTargetEncoder:
    classes_ = ["Approved", "Rejected"]


@pytest.fixture
def fitted_artifacts(tmp_path: Path) -> dict[str, Path]:
    rng = np.random.RandomState(0)
    X = pd.DataFrame({"a": rng.rand(50), "b": rng.rand(50)})
    y = (X["a"] + X["b"] > 1).astype(int)

    pipeline = Pipeline([("scaler", StandardScaler())])
    pipeline.fit(X)

    model = RandomForestClassifier(n_estimators=10, random_state=0)
    model.fit(pipeline.transform(X), y)

    pipeline_path = tmp_path / "pipeline.joblib"
    model_path = tmp_path / "model.pkl"
    encoder_path = tmp_path / "encoder.joblib"
    joblib.dump(pipeline, pipeline_path)
    joblib.dump(model, model_path)
    joblib.dump(_FakeTargetEncoder(), encoder_path)

    return {"pipeline": pipeline_path, "model": model_path, "encoder": encoder_path}


def test_predictor_load_and_predict(fitted_artifacts: dict[str, Path]) -> None:
    predictor = Predictor.load(
        fitted_artifacts["pipeline"], fitted_artifacts["model"], fitted_artifacts["encoder"]
    )
    raw_df = pd.DataFrame({"a": [0.9, 0.1], "b": [0.9, 0.1]})

    proba = predictor.predict_proba(raw_df)
    preds = predictor.predict(raw_df)
    labels = predictor.predict_labels(raw_df)

    assert proba.shape == (2, 2)
    assert set(preds.tolist()) <= {0, 1}
    assert all(label in {"Approved", "Rejected"} for label in labels)


def test_predictor_without_target_encoder_cannot_decode_labels(
    fitted_artifacts: dict[str, Path],
) -> None:
    predictor = Predictor.load(fitted_artifacts["pipeline"], fitted_artifacts["model"])
    raw_df = pd.DataFrame({"a": [0.5], "b": [0.5]})

    predictor.predict(raw_df)  # still works without the encoder
    with pytest.raises(InferenceError):
        predictor.predict_labels(raw_df)


def test_predictor_load_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(InferenceError):
        Predictor.load(tmp_path / "missing_pipeline.joblib", tmp_path / "missing_model.pkl")
