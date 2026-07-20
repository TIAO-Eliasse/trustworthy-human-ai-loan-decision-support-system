"""Categorical and target encoding utilities.

Two distinct encoding needs are handled here:
  - Feature-side categorical columns (``education``, ``self_employed``) are
    one-hot encoded inside the sklearn pipeline (see ``build_categorical_encoder``),
    since most downstream models (linear/logistic, boosting) expect numeric
    input and one-hot avoids imposing a false ordinal relationship.
  - The target column (``loan_status``) is label-encoded separately via
    ``TargetEncoder`` — a single binary column doesn't need one-hot, and
    keeping it out of the feature ColumnTransformer keeps the pipeline's
    input/output contract (features in, features out) clean.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

from loan_ai.utils.exceptions import PipelineError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


def build_categorical_encoder() -> OneHotEncoder:
    """Build a one-hot encoder for feature-side categorical columns.

    ``handle_unknown="ignore"`` ensures an unseen category at inference time
    (e.g. a new value in ``education``) produces an all-zero row instead of
    raising, so a single bad input can't crash the whole batch. ``drop="if_binary"``
    avoids an entirely redundant column for the binary categoricals in this
    dataset (``education``, ``self_employed``).

    Returns:
        An unfitted ``OneHotEncoder`` instance.
    """
    return OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)


class TargetEncoder:
    """Encodes the binary target column (e.g. 'Approved'/'Rejected') to 0/1.

    Thin wrapper around :class:`sklearn.preprocessing.LabelEncoder` that
    enforces the "fit on train only" discipline and fails loudly if a split
    contains a class never seen during fitting — which would otherwise
    silently corrupt evaluation metrics on that split.
    """

    def __init__(self) -> None:
        self._encoder = LabelEncoder()
        self._is_fitted = False

    def fit(self, y: pd.Series) -> TargetEncoder:
        """Fit the encoder on the training target values.

        Args:
            y: Training target values (already whitespace-stripped strings).

        Returns:
            self, for chaining.
        """
        self._encoder.fit(y.astype(str).str.strip())
        self._is_fitted = True
        logger.info(
            "Target encoder fitted. Classes: %s -> %s",
            list(self._encoder.classes_),
            list(range(len(self._encoder.classes_))),
        )
        return self

    def transform(self, y: pd.Series) -> np.ndarray:
        """Transform target values to integer-encoded labels.

        Args:
            y: Target values to encode (train, validation, or test split).

        Returns:
            An array of integer-encoded labels.

        Raises:
            PipelineError: If the encoder has not been fitted yet, or if
                ``y`` contains a class unseen during ``fit``.
        """
        if not self._is_fitted:
            raise PipelineError("TargetEncoder must be fit before calling transform()")

        y_clean = y.astype(str).str.strip()
        unseen = set(y_clean.unique()) - set(self._encoder.classes_)
        if unseen:
            raise PipelineError(f"Target split contains unseen class(es): {unseen}")
        return self._encoder.transform(y_clean)

    def fit_transform(self, y: pd.Series) -> np.ndarray:
        """Fit on ``y`` and immediately transform it."""
        self.fit(y)
        return self.transform(y)

    @property
    def classes_(self) -> list[str]:
        """Ordered list of original class labels, indexed by their encoded value."""
        return list(self._encoder.classes_)
