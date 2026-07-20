from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from loan_ai.data.loader import display_basic_info, load_raw_data
from loan_ai.utils.exceptions import DataLoadError


def test_load_raw_data_success(tmp_path: Path, raw_dataframe: pd.DataFrame) -> None:
    csv_path = tmp_path / "data.csv"
    raw_dataframe.to_csv(csv_path, index=False)

    df = load_raw_data(csv_path)

    assert df.shape == raw_dataframe.shape
    assert list(df.columns) == list(raw_dataframe.columns)


def test_load_raw_data_strips_column_whitespace(tmp_path: Path) -> None:
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("loan_id, income_annum\n1,1000\n2,2000\n", encoding="utf-8")

    df = load_raw_data(csv_path)

    assert list(df.columns) == ["loan_id", "income_annum"]


def test_load_raw_data_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(DataLoadError):
        load_raw_data(tmp_path / "does_not_exist.csv")


def test_load_raw_data_empty_file_raises(tmp_path: Path) -> None:
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("", encoding="utf-8")

    with pytest.raises(DataLoadError):
        load_raw_data(csv_path)


def test_display_basic_info(raw_dataframe: pd.DataFrame) -> None:
    info = display_basic_info(raw_dataframe)

    assert info["n_rows"] == raw_dataframe.shape[0]
    assert info["n_columns"] == raw_dataframe.shape[1]
    assert set(info["columns"]) == set(raw_dataframe.columns)
    assert info["missing_values_per_column"]["loan_id"] == 0
