"""Shared fixtures for loan_ai.xai tests: a small, fully-fitted LoanExplainer
built from synthetic raw applicant data, so every xai submodule can be
tested without touching the real dataset or artifacts on disk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from loan_ai.feature_engineering.encoding import TargetEncoder
from loan_ai.preprocessing.pipeline import build_preprocessing_pipeline
from loan_ai.utils.config import (
    ArtifactsConfig,
    ColumnsConfig,
    DataConfig,
    FeatureEngineeringConfig,
    ReportsConfig,
    SplitConfig,
    ValidationConfig,
)
from loan_ai.xai.explainer import RAW_INPUT_COLUMNS, LoanExplainer

_NUMERICAL_RAW = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]
_CATEGORICAL_RAW = ["education", "self_employed"]


def _make_raw_dataframe(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    income = rng.uniform(1_000_000, 10_000_000, n)
    loan_amount = rng.uniform(500_000, 30_000_000, n)
    df = pd.DataFrame(
        {
            "no_of_dependents": rng.randint(0, 6, n),
            "income_annum": income,
            "loan_amount": loan_amount,
            "loan_term": rng.uniform(2, 20, n),
            "residential_assets_value": rng.uniform(0, 20_000_000, n),
            "commercial_assets_value": rng.uniform(0, 20_000_000, n),
            "luxury_assets_value": rng.uniform(0, 20_000_000, n),
            "bank_asset_value": rng.uniform(0, 20_000_000, n),
            "education": rng.choice(["Graduate", "Not Graduate"], n),
            "self_employed": rng.choice(["Yes", "No"], n),
        }
    )
    # Loosely realistic target: a high loan-to-income ratio drives rejection.
    ratio = loan_amount / income
    noise = rng.normal(0, 0.5, n)
    df["loan_status"] = np.where(ratio + noise > ratio.mean(), "Rejected", "Approved")
    return df


def _make_app_config(project_root):
    from loan_ai.utils.config import AppConfig

    return AppConfig(
        project_root=project_root,
        seed=0,
        data=DataConfig(raw_path="unused.csv", target_column="loan_status", id_column="loan_id"),
        columns=ColumnsConfig(numerical=_NUMERICAL_RAW, categorical=_CATEGORICAL_RAW),
        validation=ValidationConfig(
            allowed_categorical_values={
                "education": ["Graduate", "Not Graduate"],
                "self_employed": ["Yes", "No"],
            },
            allowed_target_values=["Approved", "Rejected"],
            numerical_ranges={c: [0, None] for c in _NUMERICAL_RAW},
        ),
        split=SplitConfig(train_size=0.7, val_size=0.15, test_size=0.15),
        feature_engineering=FeatureEngineeringConfig(
            add_domain_ratios=True, add_extended_ratios=True, scale_numeric=True
        ),
        reports=ReportsConfig(
            figures_dir="reports/figures",
            validation_report_path="reports/validation.json",
            summary_report_path="reports/summary.json",
        ),
        artifacts=ArtifactsConfig(
            processed_dir="data/processed",
            pipeline_path="artifacts/preprocessing/pipeline.joblib",
            target_encoder_path="artifacts/preprocessing/target_encoder.joblib",
        ),
    )


@pytest.fixture
def loan_explainer(tmp_path) -> LoanExplainer:
    """A fully-fitted, small LoanExplainer built from synthetic raw data."""
    raw_df = _make_raw_dataframe(n=300, seed=0)

    app_config = _make_app_config(tmp_path)
    pipeline = build_preprocessing_pipeline(app_config)

    target_encoder = TargetEncoder()
    y = target_encoder.fit_transform(raw_df["loan_status"])

    X_raw = raw_df[RAW_INPUT_COLUMNS]
    X_processed = pipeline.fit_transform(X_raw)
    from loan_ai.preprocessing.pipeline import get_output_feature_names

    feature_names = get_output_feature_names(pipeline)
    X_processed_df = pd.DataFrame(X_processed, columns=feature_names)

    rf = RandomForestClassifier(n_estimators=20, random_state=0).fit(X_processed_df, y)

    return LoanExplainer(
        model=rf, rf=rf, pipeline=pipeline, target_classes=list(target_encoder.classes_)
    )


@pytest.fixture
def raw_applicant() -> dict:
    """One representative raw applicant record."""
    return {
        "no_of_dependents": 2,
        "income_annum": 5_000_000,
        "loan_amount": 15_000_000,
        "loan_term": 10,
        "residential_assets_value": 4_000_000,
        "commercial_assets_value": 2_000_000,
        "luxury_assets_value": 1_000_000,
        "bank_asset_value": 3_000_000,
        "education": "Graduate",
        "self_employed": "No",
    }
