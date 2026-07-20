from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator

from loan_ai.uncertainty.report import (
    load_uncertainty_data,
    run_uncertainty_pipeline,
)
from loan_ai.utils.config import (
    ThresholdPolicyConfig,
    UncertaintyConfig,
    UncertaintyDataConfig,
    UncertaintyMeasuresConfig,
    UncertaintyModelConfig,
    UncertaintyReportsConfig,
)
from loan_ai.utils.exceptions import CalibrationError


def _write_split(path: Path, n_samples: int, seed: int) -> None:
    X, y = make_classification(
        n_samples=n_samples, n_features=6, weights=[0.6, 0.4], random_state=seed
    )
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(6)])
    df["loan_status"] = y
    df.to_csv(path, index=False)


def _make_config(tmp_path: Path) -> UncertaintyConfig:
    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True)
    _write_split(processed_dir / "val.csv", n_samples=150, seed=1)
    _write_split(processed_dir / "test.csv", n_samples=100, seed=2)

    X_train, y_train = make_classification(
        n_samples=200, n_features=6, weights=[0.6, 0.4], random_state=0
    )
    rf = RandomForestClassifier(n_estimators=20, random_state=0).fit(X_train, y_train)

    val_df = pd.read_csv(processed_dir / "val.csv")
    X_val = val_df.drop(columns=["loan_status"])
    y_val = val_df["loan_status"]
    calibrated = CalibratedClassifierCV(estimator=FrozenEstimator(rf), method="isotonic")
    calibrated.fit(X_val, y_val)

    model_dir = tmp_path / "artifacts" / "calibration"
    model_dir.mkdir(parents=True)
    model_path = model_dir / "best_calibrated_model.pkl"
    joblib.dump(calibrated, model_path)

    return UncertaintyConfig(
        seed=0,
        data=UncertaintyDataConfig(
            processed_dir="data/processed",
            val_file="val.csv",
            test_file="test.csv",
            target_column="loan_status",
        ),
        model=UncertaintyModelConfig(
            calibrated_model_path="artifacts/calibration/best_calibrated_model.pkl"
        ),
        uncertainty=UncertaintyMeasuresConfig(
            n_confidence_tiers=5, n_risk_coverage_thresholds=20, entropy_base=None
        ),
        thresholds=ThresholdPolicyConfig(auto_risk_factor=0.5, human_risk_factor=1.0),
        reports=UncertaintyReportsConfig(
            figures_dir="reports/figures/uncertainty",
            confidence_scores_path="reports/confidence_scores.csv",
            uncertainty_scores_path="reports/uncertainty_scores.csv",
            risk_coverage_results_path="reports/risk_coverage_results.csv",
            thresholds_path="reports/uncertainty_thresholds.json",
            report_path="reports/uncertainty_report.md",
        ),
        project_root=tmp_path,
    )


def test_load_uncertainty_data(tmp_path: Path) -> None:
    config = _make_config(tmp_path)

    data = load_uncertainty_data(config)

    assert len(data.X_val) == 150
    assert len(data.X_test) == 100
    assert "loan_status" not in data.feature_names


def test_load_uncertainty_data_missing_file_raises(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    (config.resolve("data/processed") / "test.csv").unlink()

    with pytest.raises(CalibrationError):
        load_uncertainty_data(config)


def test_run_uncertainty_pipeline_end_to_end(tmp_path: Path) -> None:
    config = _make_config(tmp_path)

    artifacts = run_uncertainty_pipeline(config)

    assert len(artifacts.test_profile.confidence) == 100
    assert artifacts.thresholds["auto_threshold"] >= artifacts.thresholds["human_threshold"]
    assert 0 <= artifacts.aurc <= 1 or artifacts.aurc != artifacts.aurc  # allow nan

    assert config.resolve(config.reports.confidence_scores_path).is_file()
    assert config.resolve(config.reports.uncertainty_scores_path).is_file()
    assert config.resolve(config.reports.risk_coverage_results_path).is_file()
    assert config.resolve(config.reports.thresholds_path).is_file()
    assert config.resolve(config.reports.report_path).is_file()

    scores = pd.read_csv(config.resolve(config.reports.uncertainty_scores_path))
    expected_columns = {
        "predicted_class",
        "predicted_proba_positive",
        "true_label",
        "correct",
        "confidence",
        "margin_confidence",
        "entropy",
        "voting_variance",
        "voting_disagreement",
        "prediction_variance",
        "uncertainty_score",
        "confidence_tier",
        "decision_route",
    }
    assert expected_columns <= set(scores.columns)
    assert len(scores) == 100

    report_text = config.resolve(config.reports.report_path).read_text(encoding="utf-8")
    assert "Module 4" in report_text
    assert "Automatic AI Decision" in report_text

    figures_dir = config.resolve(config.reports.figures_dir)
    assert (figures_dir / "confidence_histogram.html").is_file()
    assert (figures_dir / "risk_coverage_curve.html").is_file()
