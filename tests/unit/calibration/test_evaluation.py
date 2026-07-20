from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from loan_ai.calibration.evaluation import (
    METHOD_DISPLAY_NAMES,
    ORIGINAL_MODEL_NAME,
    build_predictions,
    evaluate_models,
    load_calibration_data,
    run_calibration_pipeline,
    select_best_calibrated_model,
)
from loan_ai.utils.config import (
    CalibrationArtifactsConfig,
    CalibrationConfig,
    CalibrationDataConfig,
    CalibrationMethodsConfig,
    CalibrationModelConfig,
    CalibrationReportsConfig,
)
from loan_ai.utils.exceptions import CalibrationError
from loan_ai.utils.io import load_json


def _write_split(path: Path, n_samples: int, seed: int) -> None:
    X, y = make_classification(
        n_samples=n_samples, n_features=6, weights=[0.6, 0.4], random_state=seed
    )
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(6)])
    df["loan_status"] = y
    df.to_csv(path, index=False)


def _make_config(tmp_path: Path) -> CalibrationConfig:
    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True)
    _write_split(processed_dir / "val.csv", n_samples=150, seed=1)
    _write_split(processed_dir / "test.csv", n_samples=100, seed=2)

    # Train a base model on independent data and persist it, like Module 2 would.
    X_train, y_train = make_classification(
        n_samples=200, n_features=6, weights=[0.6, 0.4], random_state=0
    )
    base_model = RandomForestClassifier(n_estimators=15, random_state=0).fit(X_train, y_train)
    model_dir = tmp_path / "artifacts" / "models"
    model_dir.mkdir(parents=True)
    model_path = model_dir / "baseline_random_forest.pkl"
    joblib.dump(base_model, model_path)

    return CalibrationConfig(
        seed=0,
        data=CalibrationDataConfig(
            processed_dir="data/processed",
            val_file="val.csv",
            test_file="test.csv",
            target_column="loan_status",
        ),
        model=CalibrationModelConfig(base_model_path="artifacts/models/baseline_random_forest.pkl"),
        calibration=CalibrationMethodsConfig(methods=["sigmoid", "isotonic"], n_bins=5),
        reports=CalibrationReportsConfig(
            figures_dir="reports/figures/calibration",
            calibration_report_path="reports/calibration_report.json",
        ),
        artifacts=CalibrationArtifactsConfig(
            model_dir="artifacts/calibration",
            best_calibrated_model_filename="best_calibrated_model.pkl",
            sigmoid_model_filename="calibrated_sigmoid.pkl",
            isotonic_model_filename="calibrated_isotonic.pkl",
        ),
        project_root=tmp_path,
    )


def test_load_calibration_data(tmp_path: Path) -> None:
    config = _make_config(tmp_path)

    data = load_calibration_data(config)

    assert len(data.X_val) == 150
    assert len(data.X_test) == 100
    assert "loan_status" not in data.feature_names


def test_load_calibration_data_missing_file_raises(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    (config.resolve("data/processed") / "val.csv").unlink()

    with pytest.raises(CalibrationError):
        load_calibration_data(config)


def test_select_best_calibrated_model_picks_lowest_ece() -> None:
    results = {
        "Original (uncalibrated)": {"ece": 0.10, "brier_score": 0.05},
        "Platt Scaling (Sigmoid)": {"ece": 0.02, "brier_score": 0.06},
        "Isotonic Regression": {"ece": 0.03, "brier_score": 0.01},
    }

    best_name, justification = select_best_calibrated_model(results)

    assert best_name == "Platt Scaling (Sigmoid)"
    assert "ECE=0.0200" in justification


def test_select_best_calibrated_model_tiebreaks_on_brier() -> None:
    results = {
        "A": {"ece": 0.05, "brier_score": 0.09},
        "B": {"ece": 0.05, "brier_score": 0.02},
    }

    best_name, _ = select_best_calibrated_model(results)

    assert best_name == "B"


def test_build_predictions_and_evaluate_models(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    data = load_calibration_data(config)
    from loan_ai.calibration.utils import load_base_model

    base_model = load_base_model(config.base_model_path)

    predictions = build_predictions({ORIGINAL_MODEL_NAME: base_model}, data.X_test)
    results = evaluate_models(data.y_test.to_numpy(), predictions, n_bins=5)

    assert ORIGINAL_MODEL_NAME in predictions
    assert "ece" in results[ORIGINAL_MODEL_NAME]


def test_run_calibration_pipeline_end_to_end(tmp_path: Path) -> None:
    config = _make_config(tmp_path)

    artifacts = run_calibration_pipeline(config)

    assert artifacts.best_model_name in (
        [ORIGINAL_MODEL_NAME] + list(METHOD_DISPLAY_NAMES.values())
    )
    assert set(artifacts.results.keys()) == {
        ORIGINAL_MODEL_NAME,
        "Platt Scaling (Sigmoid)",
        "Isotonic Regression",
    }

    assert config.best_calibrated_model_path.is_file()
    assert (config.resolve("artifacts/calibration") / "calibrated_sigmoid.pkl").is_file()
    assert (config.resolve("artifacts/calibration") / "calibrated_isotonic.pkl").is_file()

    report = load_json(config.resolve(config.reports.calibration_report_path))
    assert "results" in report
    assert "val_probability_analysis" in report
    assert "best_model_name" in report

    figures_dir = config.resolve(config.reports.figures_dir)
    assert (figures_dir / "calibration_curve.html").is_file()
    assert (figures_dir / "reliability_diagram.html").is_file()
