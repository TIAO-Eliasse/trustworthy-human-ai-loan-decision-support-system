"""Inference-time wrapper combining the fitted preprocessing pipeline and model.

This is the "reusable for inference" pipeline: it takes a raw applicant
DataFrame (the same shape as rows in ``Loan_approval_dataset.csv``, minus
``loan_id``/``loan_status``) and produces predictions, without ever
re-fitting the preprocessing pipeline — it only loads and applies the
artifacts already fit in Module 1 (pipeline) and Module 2 (model).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from loan_ai.utils.exceptions import InferenceError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


class Predictor:
    """Combines a fitted preprocessing pipeline and a fitted classifier for inference."""

    def __init__(
        self,
        preprocessing_pipeline: Any,
        model: Any,
        target_classes: list[str] | None = None,
    ) -> None:
        """Initialize the predictor with already-fitted components.

        Args:
            preprocessing_pipeline: A fitted sklearn ``Pipeline`` (or any
                object exposing ``.transform()``) from Module 1.
            model: A fitted classifier exposing ``predict``/``predict_proba``.
            target_classes: Ordered class labels (index -> label), from the
                Module 1 ``TargetEncoder``, used to decode predictions back
                to ``"Approved"``/``"Rejected"``. Optional — without it,
                ``predict_labels`` is unavailable but ``predict``/
                ``predict_proba`` still work on the encoded 0/1 scale.
        """
        self._pipeline = preprocessing_pipeline
        self._model = model
        self._target_classes = target_classes

    @classmethod
    def load(
        cls,
        pipeline_path: str | Path,
        model_path: str | Path,
        target_encoder_path: str | Path | None = None,
    ) -> Predictor:
        """Load a predictor from persisted joblib artifacts.

        Args:
            pipeline_path: Path to the fitted preprocessing pipeline
                (``artifacts/preprocessing/pipeline.joblib``).
            model_path: Path to the fitted model
                (``artifacts/models/best_random_forest.pkl``).
            target_encoder_path: Optional path to the fitted
                ``TargetEncoder`` (``artifacts/preprocessing/target_encoder.joblib``),
                enabling ``predict_labels``.

        Returns:
            A ready-to-use ``Predictor``.

        Raises:
            InferenceError: If any required artifact file is missing or fails to load.
        """

        def _load_joblib(path: str | Path, description: str) -> Any:
            path = Path(path)
            if not path.is_file():
                raise InferenceError(f"{description} not found: {path}")
            try:
                return joblib.load(path)
            except Exception as exc:
                raise InferenceError(f"Failed to load {description} from {path}: {exc}") from exc

        pipeline = _load_joblib(pipeline_path, "Preprocessing pipeline")
        model = _load_joblib(model_path, "Model")

        target_classes = None
        if target_encoder_path is not None:
            target_encoder = _load_joblib(target_encoder_path, "Target encoder")
            target_classes = list(target_encoder.classes_)

        logger.info(
            "Predictor loaded: pipeline=%s, model=%s, target_classes=%s",
            pipeline_path,
            model_path,
            target_classes,
        )
        return cls(pipeline, model, target_classes)

    def predict_proba(self, raw_df: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities from raw applicant data.

        Args:
            raw_df: Raw feature DataFrame (same columns as the training
                features, before preprocessing).

        Returns:
            Array of shape ``(n_samples, 2)`` with [P(class 0), P(class 1)].

        Raises:
            InferenceError: If preprocessing or prediction fails.
        """
        try:
            X = self._pipeline.transform(raw_df)
            return self._model.predict_proba(X)
        except Exception as exc:
            raise InferenceError(f"Failed to predict probabilities: {exc}") from exc

    def predict(self, raw_df: pd.DataFrame) -> np.ndarray:
        """Predict encoded class labels (0/1) from raw applicant data.

        Args:
            raw_df: Raw feature DataFrame.

        Returns:
            Array of encoded predictions (0/1).

        Raises:
            InferenceError: If preprocessing or prediction fails.
        """
        try:
            X = self._pipeline.transform(raw_df)
            return self._model.predict(X)
        except Exception as exc:
            raise InferenceError(f"Failed to predict: {exc}") from exc

    def predict_labels(self, raw_df: pd.DataFrame) -> list[str]:
        """Predict and decode back to original string labels (e.g. Approved/Rejected).

        Args:
            raw_df: Raw feature DataFrame.

        Returns:
            List of decoded string labels, one per row.

        Raises:
            InferenceError: If no target encoder classes were loaded, or
                prediction fails.
        """
        if self._target_classes is None:
            raise InferenceError(
                "Cannot decode labels: Predictor was loaded without a target encoder"
            )
        encoded = self.predict(raw_df)
        return [self._target_classes[i] for i in encoded]
