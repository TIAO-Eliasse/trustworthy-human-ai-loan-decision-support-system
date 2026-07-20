from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from loan_ai.preprocessing.pipeline import (
    build_preprocessing_pipeline,
    fit_transform_splits,
    get_output_feature_names,
)
from loan_ai.utils.config import (
    AppConfig,
    ArtifactsConfig,
    ColumnsConfig,
    DataConfig,
    FeatureEngineeringConfig,
    ReportsConfig,
    SplitConfig,
    ValidationConfig,
)
from loan_ai.utils.exceptions import PipelineError


def _make_config(add_domain_ratios: bool, scale_numeric: bool) -> AppConfig:
    return AppConfig(
        seed=42,
        data=DataConfig(raw_path="raw.csv", target_column="loan_status", id_column="loan_id"),
        columns=ColumnsConfig(
            numerical=["income_annum", "loan_amount"],
            categorical=["education"],
        ),
        validation=ValidationConfig(
            allowed_categorical_values={"education": ["Graduate", "Not Graduate"]},
            allowed_target_values=["Approved", "Rejected"],
            numerical_ranges={"income_annum": [0, None], "loan_amount": [0, None]},
        ),
        split=SplitConfig(train_size=0.7, val_size=0.15, test_size=0.15, stratify=True),
        feature_engineering=FeatureEngineeringConfig(
            add_domain_ratios=add_domain_ratios, scale_numeric=scale_numeric
        ),
        reports=ReportsConfig(
            figures_dir="reports/figures",
            validation_report_path="reports/validation_report.json",
            summary_report_path="reports/summary_report.json",
        ),
        artifacts=ArtifactsConfig(
            processed_dir="data/processed",
            pipeline_path="artifacts/preprocessing/pipeline.joblib",
            target_encoder_path="artifacts/preprocessing/target_encoder.joblib",
        ),
        project_root=Path("."),
    )


@pytest.fixture
def feature_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "income_annum": [1000, 2000, None, 4000, 5000, 6000],
            "loan_amount": [500, 1000, 1500, 2000, 2500, 3000],
            "education": ["Graduate", "Not Graduate", "Graduate", None, "Graduate", "Not Graduate"],
        }
    )


def test_pipeline_fits_and_transforms_without_leakage(feature_df: pd.DataFrame) -> None:
    config = _make_config(add_domain_ratios=True, scale_numeric=True)
    pipeline = build_preprocessing_pipeline(config)

    train_X = feature_df.iloc[:4]
    val_X = feature_df.iloc[4:5]
    test_X = feature_df.iloc[5:6]

    train_t, val_t, test_t = fit_transform_splits(pipeline, train_X, val_X, test_X)

    feature_names = get_output_feature_names(pipeline)
    assert list(train_t.columns) == feature_names
    assert not train_t.isna().any().any()
    assert not val_t.isna().any().any()
    assert not test_t.isna().any().any()
    # loan_to_income_ratio is computable from this fixture's columns; total_assets_value
    # is not, since no asset columns are present here.
    assert any("loan_to_income_ratio" in name for name in feature_names)
    assert not any("total_assets_value" in name for name in feature_names)


def test_pipeline_without_domain_ratios(feature_df: pd.DataFrame) -> None:
    config = _make_config(add_domain_ratios=False, scale_numeric=False)
    pipeline = build_preprocessing_pipeline(config)

    train_t, val_t, test_t = fit_transform_splits(
        pipeline, feature_df.iloc[:4], feature_df.iloc[4:5], feature_df.iloc[5:6]
    )

    feature_names = get_output_feature_names(pipeline)
    assert not any("ratio" in name for name in feature_names)
    assert train_t.shape[0] == 4


def test_get_output_feature_names_before_fit_raises() -> None:
    config = _make_config(add_domain_ratios=True, scale_numeric=True)
    pipeline = build_preprocessing_pipeline(config)

    with pytest.raises(PipelineError):
        get_output_feature_names(pipeline)
