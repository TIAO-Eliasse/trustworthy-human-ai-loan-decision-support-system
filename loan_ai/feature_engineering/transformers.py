"""Custom sklearn-compatible transformers for domain-specific features.

Implemented as proper ``BaseEstimator``/``TransformerMixin`` subclasses so
they compose inside a standard ``sklearn.pipeline.Pipeline`` alongside
built-in transformers, and are serializable with the rest of the pipeline
via ``joblib``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)

# Names of the derived columns this transformer adds — exposed as constants
# so downstream code (e.g. the ColumnTransformer feature list) can reference
# them without hardcoding string literals in multiple places.
TOTAL_ASSETS_COLUMN = "total_assets_value"
LOAN_TO_INCOME_RATIO_COLUMN = "loan_to_income_ratio"
ASSET_TO_LOAN_RATIO_COLUMN = "asset_to_loan_ratio"
INCOME_PER_DEPENDENT_COLUMN = "income_per_dependent"

DERIVED_RATIO_COLUMNS = [
    TOTAL_ASSETS_COLUMN,
    LOAN_TO_INCOME_RATIO_COLUMN,
    ASSET_TO_LOAN_RATIO_COLUMN,
    INCOME_PER_DEPENDENT_COLUMN,
]

# Extended features (opt-in via DomainRatioFeatureAdder(include_extended=True)):
# more elaborate interactions, tried when the base ratios above leave a weak
# signal (e.g. the no-cibil_score ablation) and worth searching for more
# structure in the applicant's own raw financial data.
DEBT_SERVICE_RATIO_COLUMN = "debt_service_ratio"
DEPENDENTS_ADJUSTED_BURDEN_COLUMN = "dependents_adjusted_burden"

EXTENDED_RATIO_COLUMNS = [
    DEBT_SERVICE_RATIO_COLUMN,
    DEPENDENTS_ADJUSTED_BURDEN_COLUMN,
]

_ASSET_COLUMNS = [
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]


class DomainRatioFeatureAdder(BaseEstimator, TransformerMixin):
    """Adds domain-driven ratio features to a loan applicant DataFrame.

    Adds four columns, standard in credit-risk modeling:
      - ``total_assets_value``: sum of all asset value columns — overall
        financial strength, rather than four fragmented asset columns.
      - ``loan_to_income_ratio``: requested loan amount relative to income —
        a standard debt-burden indicator (higher means harder to repay).
      - ``asset_to_loan_ratio``: total assets relative to the requested loan —
        collateral/repayment-capacity indicator.
      - ``income_per_dependent``: annual income divided by household size
        (``no_of_dependents + 1``, the ``+1`` accounting for the applicant
        themselves) — distinguishes a high income supporting many dependents
        from the same income supporting none, which raw ``income_annum``
        cannot.

    Division-by-zero (an applicant with zero annual income or a zero loan
    amount) is guarded against by replacing a zero denominator with NaN,
    which the downstream imputer then fills — it is not treated as an error,
    since zero income is a valid (if unusual) input value. ``no_of_dependents``
    never reaches zero in the denominator because of the ``+ 1`` offset, so
    ``income_per_dependent`` needs no such guard.

    Two further columns are added when ``include_extended=True``:
      - ``debt_service_ratio``: ``(loan_amount / loan_term) / income_annum`` —
        an annualized repayment burden relative to income, more precise than
        ``loan_to_income_ratio`` alone since it accounts for how long the
        applicant has to repay (the same loan amount over 2 years is a much
        heavier annual burden than over 20).
      - ``dependents_adjusted_burden``: ``loan_to_income_ratio * (no_of_dependents + 1)``
        — the same debt burden is riskier for a larger household; an explicit
        interaction term, since a modest ensemble of shallow-ish trees can
        need more splits/data to rediscover this combination on its own than
        if it's handed the product directly.

    This transformer is stateless (``fit`` is a no-op) but implements the
    full estimator API so it can be placed inside a ``Pipeline``.
    """

    def __init__(self, include_extended: bool = False) -> None:
        self.include_extended = include_extended

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> DomainRatioFeatureAdder:
        """No-op fit; present to satisfy the scikit-learn estimator API."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``X`` with the derived ratio columns appended.

        Args:
            X: Input DataFrame containing the raw asset/income/loan columns.

        Returns:
            A new DataFrame with the original columns plus
            ``DERIVED_RATIO_COLUMNS`` (and ``EXTENDED_RATIO_COLUMNS`` if
            ``self.include_extended``).
        """
        X = X.copy()

        available_assets = [c for c in _ASSET_COLUMNS if c in X.columns]
        X[TOTAL_ASSETS_COLUMN] = X[available_assets].sum(axis=1) if available_assets else np.nan

        if "loan_amount" in X.columns and "income_annum" in X.columns:
            safe_income = X["income_annum"].replace(0, np.nan)
            X[LOAN_TO_INCOME_RATIO_COLUMN] = X["loan_amount"] / safe_income
        else:
            safe_income = None
            X[LOAN_TO_INCOME_RATIO_COLUMN] = np.nan

        if "loan_amount" in X.columns:
            safe_loan = X["loan_amount"].replace(0, np.nan)
            X[ASSET_TO_LOAN_RATIO_COLUMN] = X[TOTAL_ASSETS_COLUMN] / safe_loan
        else:
            X[ASSET_TO_LOAN_RATIO_COLUMN] = np.nan

        if "income_annum" in X.columns and "no_of_dependents" in X.columns:
            household_size = X["no_of_dependents"] + 1
            X[INCOME_PER_DEPENDENT_COLUMN] = X["income_annum"] / household_size
        else:
            household_size = None
            X[INCOME_PER_DEPENDENT_COLUMN] = np.nan

        if self.include_extended:
            if "loan_amount" in X.columns and "loan_term" in X.columns and safe_income is not None:
                safe_term = X["loan_term"].replace(0, np.nan)
                X[DEBT_SERVICE_RATIO_COLUMN] = (X["loan_amount"] / safe_term) / safe_income
            else:
                X[DEBT_SERVICE_RATIO_COLUMN] = np.nan

            if household_size is not None:
                X[DEPENDENTS_ADJUSTED_BURDEN_COLUMN] = (
                    X[LOAN_TO_INCOME_RATIO_COLUMN] * household_size
                )
            else:
                X[DEPENDENTS_ADJUSTED_BURDEN_COLUMN] = np.nan

        return X

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        """Return output feature names (input features plus derived ratios)."""
        base = list(input_features) if input_features is not None else []
        extra = (
            [*DERIVED_RATIO_COLUMNS, *EXTENDED_RATIO_COLUMNS]
            if self.include_extended
            else DERIVED_RATIO_COLUMNS
        )
        return np.array([*base, *extra])
