"""CLI entry point for Module 1: Data Engineering.

Runs the full pipeline end to end:
    load -> validate -> clean -> summarize + plot -> split ->
    fit/transform preprocessing pipeline -> encode target -> persist artifacts

Usage:
    python scripts/run_data_engineering.py [--config configs/data_engineering.yaml]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loan_ai.data.loader import display_basic_info, load_raw_data
from loan_ai.data.splitter import split_data
from loan_ai.data.summary import generate_summary_report, save_summary_report
from loan_ai.data.validator import generate_validation_report, save_validation_report
from loan_ai.data.visualization import generate_all_figures
from loan_ai.feature_engineering.encoding import TargetEncoder
from loan_ai.preprocessing.pipeline import build_preprocessing_pipeline, fit_transform_splits
from loan_ai.preprocessing.preprocessor import clean_data
from loan_ai.utils.config import load_config
from loan_ai.utils.exceptions import LoanAIError
from loan_ai.utils.logging import get_logger
from loan_ai.utils.seed import set_global_seed

logger = get_logger(__name__)

_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "data_engineering.yaml"


def run(config_path: Path) -> None:
    """Execute the full Module 1 Data Engineering pipeline.

    Args:
        config_path: Path to the data engineering YAML configuration file.
    """
    config = load_config(config_path)
    set_global_seed(config.seed)

    # 1. Load
    raw_path = config.resolve(config.data.raw_path)
    df_raw = load_raw_data(raw_path)
    display_basic_info(df_raw)

    # 2. Validate (on raw data, before any cleaning)
    validation_report = generate_validation_report(df_raw, config)
    save_validation_report(validation_report, config.resolve(config.reports.validation_report_path))
    if not validation_report["is_valid"]:
        logger.warning(
            "Validation flagged issue(s) on raw data: %s — cleaning step will address "
            "duplicates/whitespace; genuinely invalid values are NOT auto-corrected.",
            validation_report["hard_failures"],
        )

    # 3. Clean
    df_clean, cleaning_summary = clean_data(
        df_raw,
        target_column=config.data.target_column,
        id_column=config.data.id_column,
        numerical_columns=config.columns.numerical,
        categorical_columns=config.columns.categorical,
    )

    # 4. Exploratory summary + figures (on clean data)
    summary_report = generate_summary_report(df_clean, config)
    summary_report["cleaning_summary"] = cleaning_summary
    save_summary_report(summary_report, config.resolve(config.reports.summary_report_path))
    generate_all_figures(df_clean, config)

    # 5. Split (stratified, before any statistic is learned)
    train_df, val_df, test_df = split_data(
        df_clean,
        target_column=config.data.target_column,
        train_size=config.split.train_size,
        val_size=config.split.val_size,
        test_size=config.split.test_size,
        seed=config.seed,
        stratify=config.split.stratify,
    )

    feature_columns = config.columns.all_features
    train_X, val_X, test_X = (
        train_df[feature_columns],
        val_df[feature_columns],
        test_df[feature_columns],
    )

    # 6. Fit preprocessing pipeline on train only, transform all splits
    pipeline = build_preprocessing_pipeline(config)
    train_X_t, val_X_t, test_X_t = fit_transform_splits(pipeline, train_X, val_X, test_X)

    # 7. Encode target (fit on train only)
    target_encoder = TargetEncoder()
    train_y = target_encoder.fit_transform(train_df[config.data.target_column])
    val_y = target_encoder.transform(val_df[config.data.target_column])
    test_y = target_encoder.transform(test_df[config.data.target_column])

    target_column = config.data.target_column
    train_out = train_X_t.assign(**{target_column: train_y})
    val_out = val_X_t.assign(**{target_column: val_y})
    test_out = test_X_t.assign(**{target_column: test_y})

    # 8. Persist processed datasets, pipeline, and encoder
    processed_dir = config.resolve(config.artifacts.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    train_out.to_csv(processed_dir / "train.csv", index=False)
    val_out.to_csv(processed_dir / "val.csv", index=False)
    test_out.to_csv(processed_dir / "test.csv", index=False)
    logger.info("Saved processed train/val/test datasets to %s", processed_dir)

    pipeline_path = config.resolve(config.artifacts.pipeline_path)
    pipeline_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, pipeline_path)
    logger.info("Saved fitted preprocessing pipeline to %s", pipeline_path)

    encoder_path = config.resolve(config.artifacts.target_encoder_path)
    encoder_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(target_encoder, encoder_path)
    logger.info("Saved fitted target encoder to %s", encoder_path)

    logger.info("Module 1 (Data Engineering) completed successfully.")


def main() -> None:
    """Parse CLI arguments and run the Data Engineering pipeline."""
    parser = argparse.ArgumentParser(description="Run the Module 1 Data Engineering pipeline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_CONFIG,
        help="Path to the data engineering YAML configuration file.",
    )
    args = parser.parse_args()

    try:
        run(args.config)
    except LoanAIError as exc:
        logger.error("Data Engineering pipeline failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
