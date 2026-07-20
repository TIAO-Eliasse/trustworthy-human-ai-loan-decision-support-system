from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator

from loan_ai.human_ai.report import load_human_ai_data, run_human_ai_pipeline
from loan_ai.human_ai.router import LOAN_AMOUNT_COLUMN
from loan_ai.human_ai.simulation import POLICY_ADAPTIVE
from loan_ai.utils.config import (
    BusinessRulesConfig,
    CostModelConfig,
    HumanAIConfig,
    HumanAIDataConfig,
    HumanAIModelConfig,
    HumanAIReportsConfig,
    HumanAIUncertaintyConfig,
    SimulationConfig,
)
from loan_ai.utils.exceptions import CalibrationError


def _write_split(path: Path, n_samples: int, seed: int) -> None:
    X, y = make_classification(
        n_samples=n_samples, n_features=5, weights=[0.6, 0.4], random_state=seed
    )
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(5)])
    df[LOAN_AMOUNT_COLUMN] = abs(X[:, 0]) * 1_000_000
    df["loan_status"] = y
    df.to_csv(path, index=False)


def _make_config(tmp_path: Path) -> HumanAIConfig:
    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True)
    _write_split(processed_dir / "val.csv", n_samples=150, seed=1)
    _write_split(processed_dir / "test.csv", n_samples=100, seed=2)

    X_train, y_train = make_classification(
        n_samples=200, n_features=5, weights=[0.6, 0.4], random_state=0
    )
    train_df = pd.DataFrame(X_train, columns=[f"feature_{i}" for i in range(5)])
    train_df[LOAN_AMOUNT_COLUMN] = abs(X_train[:, 0]) * 1_000_000
    rf = RandomForestClassifier(n_estimators=20, random_state=0).fit(train_df, y_train)

    val_df = pd.read_csv(processed_dir / "val.csv")
    X_val = val_df.drop(columns=["loan_status"])
    y_val = val_df["loan_status"]
    calibrated = CalibratedClassifierCV(estimator=FrozenEstimator(rf), method="isotonic")
    calibrated.fit(X_val, y_val)

    model_dir = tmp_path / "artifacts" / "calibration"
    model_dir.mkdir(parents=True)
    model_path = model_dir / "best_calibrated_model.pkl"
    joblib.dump(calibrated, model_path)

    return HumanAIConfig(
        seed=0,
        data=HumanAIDataConfig(
            processed_dir="data/processed",
            val_file="val.csv",
            test_file="test.csv",
            target_column="loan_status",
        ),
        model=HumanAIModelConfig(
            calibrated_model_path="artifacts/calibration/best_calibrated_model.pkl"
        ),
        uncertainty=HumanAIUncertaintyConfig(entropy_base=None),
        cost_model=CostModelConfig(
            cost_false_approval=5.0,
            cost_false_rejection=1.0,
            cost_human_review=0.3,
            cost_senior_review=0.6,
        ),
        business_rules=BusinessRulesConfig(
            max_auto_uncertainty=0.35,
            max_auto_voting_disagreement=0.15,
            high_exposure_quantile=0.9,
            max_auto_ece=0.15,
        ),
        simulation=SimulationConfig(assumed_human_accuracy=0.95, confidence_threshold=0.7),
        reports=HumanAIReportsConfig(
            figures_dir="reports/figures/human_ai",
            routing_results_path="reports/routing_results.csv",
            automation_statistics_path="reports/automation_statistics.csv",
            decision_summary_path="reports/decision_summary.json",
            report_path="reports/human_ai_report.md",
        ),
        project_root=tmp_path,
    )


def test_load_human_ai_data(tmp_path: Path) -> None:
    config = _make_config(tmp_path)

    data = load_human_ai_data(config)

    assert len(data.X_val) == 150
    assert len(data.X_test) == 100
    assert LOAN_AMOUNT_COLUMN in data.X_val.columns


def test_load_human_ai_data_missing_file_raises(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    (config.resolve("data/processed") / "test.csv").unlink()

    with pytest.raises(CalibrationError):
        load_human_ai_data(config)


def test_run_human_ai_pipeline_end_to_end(tmp_path: Path) -> None:
    config = _make_config(tmp_path)

    artifacts = run_human_ai_pipeline(config)

    assert len(artifacts.routing_results_df) == 100
    assert set(artifacts.evaluation_df["policy"]) == set(artifacts.policy_decisions.keys())
    assert POLICY_ADAPTIVE in set(artifacts.evaluation_df["policy"])

    assert config.resolve(config.reports.routing_results_path).is_file()
    assert config.resolve(config.reports.automation_statistics_path).is_file()
    assert config.resolve(config.reports.decision_summary_path).is_file()
    assert config.resolve(config.reports.report_path).is_file()

    routing_results = pd.read_csv(config.resolve(config.reports.routing_results_path))
    assert len(routing_results) == 100
    assert "decision_state" in routing_results.columns

    report_text = config.resolve(config.reports.report_path).read_text(encoding="utf-8")
    assert "Module 5" in report_text
    assert "Adaptive Routing" in report_text

    figures_dir = config.resolve(config.reports.figures_dir)
    assert (figures_dir / "decision_distribution.html").is_file()
    assert (figures_dir / "decision_flow_sankey.html").is_file()
