"""Shared pytest fixtures for the loan_ai test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def raw_dataframe() -> pd.DataFrame:
    """A small synthetic dataset shaped like the real loan approval CSV."""
    return pd.DataFrame(
        {
            "loan_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "no_of_dependents": [2, 0, 3, 3, 5, 0, 2, 1],
            "education": [
                " Graduate",
                " Not Graduate",
                " Graduate",
                " Graduate",
                " Not Graduate",
                " Graduate",
                " Graduate",
                " Not Graduate",
            ],
            "self_employed": [" No", " Yes", " No", " No", " Yes", " Yes", " No", " Yes"],
            "income_annum": [
                9600000, 4100000, 9100000, 8200000, 9800000, 4800000, 8700000, 3300000,
            ],
            "loan_amount": [
                29900000, 12200000, 29700000, 30700000, 24200000, 13500000, 33000000, 9900000,
            ],
            "loan_term": [12, 8, 20, 8, 20, 10, 4, 16],
            "cibil_score": [778, 417, 506, 467, 382, 319, 678, 610],
            "residential_assets_value": [
                2400000, 2700000, 7100000, 18200000, 12400000, 6800000, 22500000, 3100000,
            ],
            "commercial_assets_value": [
                17600000, 2200000, 4500000, 3300000, 8200000, 8300000, 14800000, 1900000,
            ],
            "luxury_assets_value": [
                22700000, 8800000, 33300000, 23300000, 29400000, 13700000, 29200000, 6700000,
            ],
            "bank_asset_value": [
                8000000, 3300000, 12800000, 7900000, 5000000, 5100000, 4300000, 2200000,
            ],
            "loan_status": [
                " Approved",
                " Rejected",
                " Rejected",
                " Rejected",
                " Rejected",
                " Rejected",
                " Approved",
                " Rejected",
            ],
        }
    )


@pytest.fixture
def numerical_columns() -> list[str]:
    return [
        "no_of_dependents",
        "income_annum",
        "loan_amount",
        "loan_term",
        "cibil_score",
        "residential_assets_value",
        "commercial_assets_value",
        "luxury_assets_value",
        "bank_asset_value",
    ]


@pytest.fixture
def categorical_columns() -> list[str]:
    return ["education", "self_employed"]
