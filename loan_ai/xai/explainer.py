"""Core Explainable AI facade.

Wraps the final production model, its fitted preprocessing pipeline, and a
cached SHAP ``TreeExplainer`` over the underlying Random Forest into one
object. Every other ``loan_ai.xai`` submodule takes a ``LoanExplainer``
rather than raw model/pipeline paths, so there is exactly one place that
knows how to turn a raw, human-readable applicant record into a
prediction, an uncertainty profile, and SHAP values.

Per the module's governing rule, every prediction/probability returned
here comes from a real call to the final model (``model.predict_proba``) --
never from the unwrapped Random Forest alone. SHAP itself is the one
necessary exception: ``TreeExplainer`` only supports tree-based estimators,
so SHAP values explain the Random Forest *inside* the final model. For the
project's current official model this is not an approximation at all --
Module 3's calibration step selected the original, uncalibrated Random
Forest as best, so the final model *is* the Random Forest (see README).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from loan_ai.calibration.utils import load_base_model
from loan_ai.uncertainty.confidence import compute_confidence, compute_margin_confidence
from loan_ai.uncertainty.entropy import compute_predictive_entropy
from loan_ai.uncertainty.report import compute_composite_uncertainty
from loan_ai.uncertainty.variance import compute_ensemble_measures, extract_random_forest
from loan_ai.utils.config import XAIConfig
from loan_ai.utils.exceptions import InferenceError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)

# The 10 raw, human-facing applicant fields the fitted preprocessing
# pipeline expects -- everything else (total assets, loan-to-income ratio,
# ...) is derived internally by the pipeline's DomainRatioFeatureAdder step.
# No cibil_score: this explainer targets the official Stage B
# no-cibil_score model (see README's "Official model decision" callout).
RAW_INPUT_COLUMNS = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
    "education",
    "self_employed",
]

APPROVED_LABEL = "Approved"
REJECTED_LABEL = "Rejected"


@dataclass
class ExplainerOutputs:
    """Predictions + uncertainty profile for one batch of applicants.

    Deliberately does not include SHAP values -- computing them is a
    separate, more expensive step (:meth:`LoanExplainer.shap_values_for_positive_class`)
    that callers who only need predictions/uncertainty shouldn't have to pay
    for (e.g. the What-If engine's fast path).
    """

    X_processed: pd.DataFrame
    predicted_class: np.ndarray
    predicted_label: list[str]
    proba_reject: np.ndarray
    proba_approve: np.ndarray
    confidence: np.ndarray
    margin_confidence: np.ndarray
    entropy: np.ndarray
    voting_disagreement: np.ndarray
    prediction_variance: np.ndarray
    uncertainty_score: np.ndarray
    trust_score: np.ndarray


class LoanExplainer:
    """Facade combining the final model, its preprocessing pipeline, and SHAP."""

    def __init__(
        self,
        model: Any,
        rf: Any,
        pipeline: Any,
        target_classes: list[str],
        entropy_base: float | None = None,
    ) -> None:
        """Wrap already-loaded artifacts. Prefer :meth:`from_config` in practice.

        Args:
            model: The final production model (predictions/probabilities
                always come from this object).
            rf: The underlying fitted ``RandomForestClassifier`` (from
                :func:`~loan_ai.uncertainty.variance.extract_random_forest`),
                used for SHAP and tree-ensemble uncertainty measures.
            pipeline: The fitted preprocessing pipeline (Module 1).
            target_classes: Ordered class labels, index 0 -> label
                (``["Approved", "Rejected"]`` for this dataset).
            entropy_base: Log base for entropy (``None`` = natural log).
        """
        self.model = model
        self.rf = rf
        self.pipeline = pipeline
        self.target_classes = target_classes
        self.entropy_base = entropy_base
        self.feature_names = list(rf.feature_names_in_)
        self._shap_explainer: shap.TreeExplainer | None = None

    @classmethod
    def from_config(cls, config: XAIConfig) -> LoanExplainer:
        """Load every artifact referenced by ``config`` and build a ready explainer.

        Args:
            config: The validated Explainable AI configuration.

        Returns:
            A ready-to-use ``LoanExplainer``.

        Raises:
            InferenceError: If any required artifact file is missing or fails to load.
        """
        model = load_base_model(config.calibrated_model_path)
        rf = extract_random_forest(model)
        pipeline = _load_joblib(config.pipeline_path, "Preprocessing pipeline")
        target_encoder = _load_joblib(config.target_encoder_path, "Target encoder")
        return cls(
            model=model, rf=rf, pipeline=pipeline, target_classes=list(target_encoder.classes_)
        )

    @property
    def shap_explainer(self) -> shap.TreeExplainer:
        """Lazily built, cached SHAP ``TreeExplainer`` over the underlying Random Forest.

        Uses the exact, tree-path-dependent Tree SHAP algorithm: no
        background dataset is needed and there is no approximation error,
        unlike KernelSHAP-style methods for arbitrary black-box models.
        """
        if self._shap_explainer is None:
            self._shap_explainer = shap.TreeExplainer(self.rf)
        return self._shap_explainer

    def transform_raw(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Turn raw applicant rows into the processed feature space the model sees.

        Args:
            raw_df: DataFrame with columns :data:`RAW_INPUT_COLUMNS`.

        Returns:
            A DataFrame with the model's 16 processed feature columns.

        Raises:
            InferenceError: If the pipeline transform fails (e.g. missing column).
        """
        try:
            array = self.pipeline.transform(raw_df)
        except Exception as exc:
            raise InferenceError(f"Failed to transform raw applicant data: {exc}") from exc
        return pd.DataFrame(array, columns=self.feature_names, index=raw_df.index)

    def shap_values_for_positive_class(self, X_processed: pd.DataFrame) -> np.ndarray:
        """SHAP values for the "Rejected" (``y=1``) class.

        Args:
            X_processed: Processed feature matrix (see :meth:`transform_raw`).

        Returns:
            Array of shape ``(n_samples, n_features)``.
        """
        explanation = self.shap_explainer(X_processed)
        values = np.asarray(explanation.values)
        if values.ndim == 3:  # (n_samples, n_features, n_classes)
            values = values[:, :, 1]
        return values

    def base_value_for_positive_class(self) -> float:
        """SHAP's expected value (baseline prediction) for the "Rejected" class."""
        expected = self.shap_explainer.expected_value
        expected = np.asarray(expected)
        return float(expected[1]) if expected.ndim > 0 else float(expected)

    def predict_proba_from_raw(self, raw_df: pd.DataFrame) -> np.ndarray:
        """Fast path: P(Rejected) only, skipping the full uncertainty profile.

        Used by search loops (counterfactual, what-if) that call this many
        times per second and only need the probability, not the tree-level
        ensemble-disagreement measures (which loop over every tree and
        dominate the cost of :meth:`explain`).

        Args:
            raw_df: Raw applicant rows.

        Returns:
            Array of P(Rejected) per row.
        """
        X_processed = self.transform_raw(raw_df)
        proba = self.model.predict_proba(X_processed)
        return proba[:, 1] if np.ndim(proba) == 2 else np.asarray(proba)

    def explain(self, raw_df: pd.DataFrame) -> ExplainerOutputs:
        """Full single-pass computation: predict + uncertainty + trust for a batch.

        Args:
            raw_df: Raw applicant rows (columns: :data:`RAW_INPUT_COLUMNS`).

        Returns:
            An :class:`ExplainerOutputs` bundle.
        """
        X_processed = self.transform_raw(raw_df)
        proba = self.model.predict_proba(X_processed)
        proba_reject = proba[:, 1] if np.ndim(proba) == 2 else np.asarray(proba)
        proba_approve = 1 - proba_reject
        predicted_class = (proba_reject >= 0.5).astype(int)
        predicted_label = [self.target_classes[c] for c in predicted_class]

        confidence = compute_confidence(proba_reject)
        margin_confidence = compute_margin_confidence(proba_reject)
        entropy = compute_predictive_entropy(proba_reject, base=self.entropy_base)
        ensemble = compute_ensemble_measures(self.rf, X_processed)
        uncertainty_score = compute_composite_uncertainty(
            entropy, ensemble["prediction_variance"], self.entropy_base
        )
        trust_score = self._compute_trust_score(margin_confidence, uncertainty_score)

        return ExplainerOutputs(
            X_processed=X_processed,
            predicted_class=predicted_class,
            predicted_label=predicted_label,
            proba_reject=proba_reject,
            proba_approve=proba_approve,
            confidence=confidence,
            margin_confidence=margin_confidence,
            entropy=entropy,
            voting_disagreement=ensemble["voting_disagreement"],
            prediction_variance=ensemble["prediction_variance"],
            uncertainty_score=uncertainty_score,
            trust_score=trust_score,
        )

    @staticmethod
    def _compute_trust_score(
        margin_confidence: np.ndarray, uncertainty_score: np.ndarray
    ) -> np.ndarray:
        """Composite ``[0, 1]`` trust score.

        Mean of margin confidence (how decisive the calibrated probability
        is, rescaled from ``[0.5, 1]`` to ``[0, 1]``) and inverted composite
        uncertainty (Module 4's entropy + tree-disagreement blend).
        Averaging rather than multiplying means neither signal can
        single-handedly veto the other, while a genuinely low-trust case
        (a decisive-looking probability whose trees actually disagree) is
        still correctly penalized by the uncertainty half.
        """
        return (margin_confidence + (1 - uncertainty_score)) / 2


def _load_joblib(path: str | Path, description: str) -> Any:
    """Load a joblib artifact, raising a clear ``InferenceError`` if missing/broken."""
    path = Path(path)
    if not path.is_file():
        raise InferenceError(f"{description} not found: {path}")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise InferenceError(f"Failed to load {description} from {path}: {exc}") from exc
