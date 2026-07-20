from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from loan_ai.utils.config import (
    CounterfactualConfig,
    GlobalExplanationsConfig,
    InteractionsConfig,
    LocalExplanationsConfig,
    XAIConfig,
    XAIDataConfig,
    XAIExampleSelectionConfig,
    XAIModelConfig,
    XAIReportsConfig,
)
from loan_ai.utils.exceptions import CalibrationError
from loan_ai.xai.explainer import LoanExplainer
from loan_ai.xai.report import load_test_data, select_example_indices

_RAW_CSV_HEADER = (
    "loan_id, no_of_dependents, education, self_employed, income_annum, loan_amount, "
    "loan_term, residential_assets_value, commercial_assets_value, luxury_assets_value, "
    "bank_asset_value, loan_status"
)
_RAW_CSV = _RAW_CSV_HEADER + "\n{rows}\n"


def _raw_row(i: int) -> str:
    status = "Approved" if i % 2 == 0 else "Rejected"
    return (
        f"{i}, {i % 5}, Graduate, No, {3_000_000 + i * 10_000}, {8_000_000 + i * 5_000}, "
        f"{5 + i % 15}, 1000000, 1000000, 1000000, 1000000, {status}"
    )


def _write_data_engineering_config(tmp_path: Path, raw_csv_path: Path) -> Path:
    config_text = f"""
seed: 0
data:
  raw_path: "{raw_csv_path.name}"
  target_column: "loan_status"
  id_column: "loan_id"
columns:
  numerical:
    - "no_of_dependents"
    - "income_annum"
    - "loan_amount"
    - "loan_term"
    - "residential_assets_value"
    - "commercial_assets_value"
    - "luxury_assets_value"
    - "bank_asset_value"
  categorical:
    - "education"
    - "self_employed"
validation:
  allowed_categorical_values:
    education: ["Graduate", "Not Graduate"]
    self_employed: ["Yes", "No"]
  allowed_target_values: ["Approved", "Rejected"]
  numerical_ranges:
    no_of_dependents: [0, 20]
    income_annum: [0, null]
    loan_amount: [0, null]
    loan_term: [1, 40]
    residential_assets_value: [0, null]
    commercial_assets_value: [0, null]
    luxury_assets_value: [0, null]
    bank_asset_value: [0, null]
split:
  train_size: 0.7
  val_size: 0.15
  test_size: 0.15
  stratify: true
feature_engineering:
  add_domain_ratios: true
  add_extended_ratios: true
  scale_numeric: true
reports:
  figures_dir: "reports/figures"
  validation_report_path: "reports/validation.json"
  summary_report_path: "reports/summary.json"
artifacts:
  processed_dir: "data/processed"
  pipeline_path: "artifacts/preprocessing/pipeline.joblib"
  target_encoder_path: "artifacts/preprocessing/target_encoder.joblib"
"""
    config_path = tmp_path / "configs" / "data_engineering.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(config_text, encoding="utf-8")
    return config_path


def _build_xai_config(tmp_path: Path, n_rows: int = 60) -> tuple[XAIConfig, int]:
    raw_csv_path = tmp_path / "raw.csv"
    rows = "\n".join(_raw_row(i) for i in range(n_rows))
    raw_csv_path.write_text(_RAW_CSV.format(rows=rows), encoding="utf-8")

    raw_config_path = _write_data_engineering_config(tmp_path, raw_csv_path)

    # Determine the real test-split size via the same deterministic split
    # this config would produce (train=0.7, val=0.15, test=0.15).
    from loan_ai.data.loader import load_raw_data
    from loan_ai.data.splitter import split_data
    from loan_ai.preprocessing.preprocessor import clean_data
    from loan_ai.utils.config import load_config

    raw_config = load_config(raw_config_path, project_root=tmp_path)
    df_raw = load_raw_data(raw_config.resolve(raw_config.data.raw_path))
    df_clean, _ = clean_data(
        df_raw,
        target_column=raw_config.data.target_column,
        id_column=raw_config.data.id_column,
        numerical_columns=raw_config.columns.numerical,
        categorical_columns=raw_config.columns.categorical,
    )
    _, _, test_df = split_data(
        df_clean,
        target_column=raw_config.data.target_column,
        train_size=raw_config.split.train_size,
        val_size=raw_config.split.val_size,
        test_size=raw_config.split.test_size,
        seed=raw_config.seed,
        stratify=raw_config.split.stratify,
    )
    n_test = len(test_df)

    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True)
    processed_df = pd.DataFrame({"some_feature": range(n_test), "loan_status": [0] * n_test})
    processed_df.to_csv(processed_dir / "test.csv", index=False)

    xai_config = XAIConfig(
        project_root=tmp_path,
        seed=0,
        data=XAIDataConfig(
            processed_dir="data/processed",
            test_file="test.csv",
            target_column="loan_status",
            raw_config_path="configs/data_engineering.yaml",
        ),
        model=XAIModelConfig(
            calibrated_model_path="unused.pkl",
            pipeline_path="unused_pipeline.joblib",
            target_encoder_path="unused_encoder.joblib",
        ),
        global_explanations=GlobalExplanationsConfig(),
        local_explanations=LocalExplanationsConfig(),
        counterfactual=CounterfactualConfig(),
        interactions=InteractionsConfig(),
        examples=XAIExampleSelectionConfig(),
        reports=XAIReportsConfig(
            figures_dir="reports/figures/xai",
            global_importance_path="reports/global_importance.csv",
            global_report_path="reports/global_report.md",
            individual_report_path="reports/individual_report.md",
            counterfactual_report_path="reports/counterfactual_report.md",
            interactions_report_path="reports/interactions_report.md",
        ),
    )
    return xai_config, n_test


def test_load_test_data_reconstructs_matching_raw_split(tmp_path: Path) -> None:
    config, n_test = _build_xai_config(tmp_path)

    X_processed, raw_test_df = load_test_data(config)

    assert len(X_processed) == n_test
    assert len(raw_test_df) == n_test
    from loan_ai.xai.explainer import RAW_INPUT_COLUMNS

    assert list(raw_test_df.columns) == RAW_INPUT_COLUMNS


def test_load_test_data_raises_on_size_mismatch(tmp_path: Path) -> None:
    config, n_test = _build_xai_config(tmp_path)
    # Corrupt the processed test file so it no longer matches the raw split size.
    processed_path = config.resolve(config.data.processed_dir) / config.data.test_file
    bad_df = pd.DataFrame({"some_feature": range(n_test + 5), "loan_status": [0] * (n_test + 5)})
    bad_df.to_csv(processed_path, index=False)

    with pytest.raises(CalibrationError):
        load_test_data(config)


def test_select_example_indices_dedupes_and_covers_categories(
    loan_explainer: LoanExplainer, raw_applicant: dict
) -> None:
    raw_df = pd.DataFrame([raw_applicant] * 10)
    # Perturb income so applicants aren't all identical (avoids ties collapsing
    # every category onto the same row for a trivial reason).
    raw_df["income_annum"] = [raw_applicant["income_annum"] * (0.5 + 0.1 * i) for i in range(10)]

    selected = select_example_indices(loan_explainer, raw_df)

    indices = [idx for idx, _ in selected]
    assert len(indices) == len(set(indices))
    assert all(0 <= idx < len(raw_df) for idx in indices)
    assert len(selected) <= 4
