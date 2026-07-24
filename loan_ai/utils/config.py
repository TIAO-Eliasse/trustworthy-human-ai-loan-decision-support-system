"""Typed, validated configuration for the Data Engineering and Model
Development pipelines.

Configuration is expressed as YAML (``configs/*.yaml``) and loaded into a
tree of :class:`pydantic.BaseModel` objects. This means a malformed config
(wrong type, missing key, typo) fails immediately with a readable error,
instead of surfacing as a cryptic ``KeyError`` deep inside a training or
preprocessing function.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from loan_ai.utils.exceptions import ConfigError
from loan_ai.utils.logging import get_logger

logger = get_logger(__name__)


def _load_yaml_mapping(
    config_path: str | Path, project_root: str | Path | None
) -> tuple[dict[str, Any], Path]:
    """Read and parse a YAML config file into a raw dict, plus its resolved root.

    Shared by every ``load_*_config`` function so path resolution and YAML
    error handling stay consistent across config types.

    Raises:
        ConfigError: If the file is missing, unreadable, or not valid YAML.
    """
    config_path = Path(config_path)
    if not config_path.is_file():
        raise ConfigError(f"Configuration file not found: {config_path}")

    resolved_root = (
        Path(project_root) if project_root is not None else config_path.resolve().parent.parent
    )

    try:
        with config_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"Configuration root must be a mapping, got {type(raw)}")

    return raw, resolved_root


class ResolvableConfig(BaseModel):
    """Base class for root config objects that resolve paths against a project root."""

    project_root: Path

    model_config = {"arbitrary_types_allowed": True}

    def resolve(self, relative_path: str) -> Path:
        """Resolve a config-relative path against the project root."""
        return self.project_root / relative_path


class DataConfig(BaseModel):
    raw_path: str
    target_column: str
    id_column: str


class ColumnsConfig(BaseModel):
    numerical: list[str]
    categorical: list[str]

    @property
    def all_features(self) -> list[str]:
        """All feature columns (excludes id and target)."""
        return [*self.numerical, *self.categorical]


class ValidationConfig(BaseModel):
    allowed_categorical_values: dict[str, list[str]]
    allowed_target_values: list[str]
    numerical_ranges: dict[str, list[float | None]]

    @field_validator("numerical_ranges")
    @classmethod
    def _ranges_have_two_bounds(
        cls, value: dict[str, list[float | None]]
    ) -> dict[str, list[float | None]]:
        for column, bounds in value.items():
            if len(bounds) != 2:
                raise ValueError(
                    f"numerical_ranges['{column}'] must be [min, max], got {bounds}"
                )
        return value


class SplitConfig(BaseModel):
    train_size: float = Field(gt=0, lt=1)
    val_size: float = Field(gt=0, lt=1)
    test_size: float = Field(gt=0, lt=1)
    stratify: bool = True

    @model_validator(mode="after")
    def _sizes_sum_to_one(self) -> SplitConfig:
        total = self.train_size + self.val_size + self.test_size
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"train_size + val_size + test_size must sum to 1.0, got {total}"
            )
        return self


class FeatureEngineeringConfig(BaseModel):
    add_domain_ratios: bool = True
    # Adds debt_service_ratio and dependents_adjusted_burden on top of the 4
    # base ratios (only takes effect when add_domain_ratios is also True).
    # Off by default to keep the official pipeline's feature set unchanged;
    # enabled for the no-cibil_score ablation, which needs to search harder
    # for signal in the applicant's own raw financial data.
    add_extended_ratios: bool = False
    scale_numeric: bool = True


class ReportsConfig(BaseModel):
    figures_dir: str
    validation_report_path: str
    summary_report_path: str


class ArtifactsConfig(BaseModel):
    processed_dir: str
    pipeline_path: str
    target_encoder_path: str


class AppConfig(ResolvableConfig):
    """Root configuration object for the Data Engineering pipeline."""

    seed: int
    data: DataConfig
    columns: ColumnsConfig
    validation: ValidationConfig
    split: SplitConfig
    feature_engineering: FeatureEngineeringConfig
    reports: ReportsConfig
    artifacts: ArtifactsConfig


def load_config(config_path: str | Path, project_root: str | Path | None = None) -> AppConfig:
    """Load and validate the Data Engineering configuration.

    Args:
        config_path: Path to the YAML configuration file.
        project_root: Directory that relative paths inside the config are
            resolved against. Defaults to the parent of the config file's
            parent directory (i.e. ``configs/../``), matching this
            project's ``configs/data_engineering.yaml`` convention.

    Returns:
        A validated :class:`AppConfig` instance.

    Raises:
        ConfigError: If the file is missing, is not valid YAML, or fails
            schema validation.
    """
    raw, resolved_root = _load_yaml_mapping(config_path, project_root)

    try:
        config = AppConfig(**raw, project_root=resolved_root)
    except Exception as exc:  # pydantic.ValidationError, re-raised as domain error
        raise ConfigError(f"Configuration validation failed for {config_path}: {exc}") from exc

    logger.info("Loaded configuration from %s (project_root=%s)", config_path, resolved_root)
    return config


# ---------------------------------------------------------------------------
# Model Development (Module 2) configuration
# ---------------------------------------------------------------------------


class ModelDataConfig(BaseModel):
    processed_dir: str
    train_file: str
    val_file: str
    test_file: str
    target_column: str


class RandomForestBaselineConfig(BaseModel):
    """Reasonable default hyperparameters for the un-tuned baseline model."""

    n_estimators: int = Field(gt=0, default=300)
    max_depth: int | None = None
    min_samples_split: int = Field(ge=2, default=2)
    min_samples_leaf: int = Field(ge=1, default=1)
    max_features: str | float | None = "sqrt"
    bootstrap: bool = True
    class_weight: str | None = "balanced"


class RandomizedSearchConfig(BaseModel):
    n_iter: int = Field(gt=0)
    cv_folds: int = Field(gt=1)
    # Repeats of the cv_folds split (RepeatedStratifiedKFold). 1 = plain
    # StratifiedKFold (the original behavior). Raise this for a noisier/weaker
    # signal, where a single CV pass is unstable enough that the "best"
    # hyperparameters found can just be fitting fold noise.
    cv_repeats: int = Field(ge=1, default=1)
    # class_weight options explored in Phase 1. Restrict to a single value
    # (e.g. ["balanced"]) to keep class balancing fixed across the search
    # instead of letting CV trade it away for a marginal, noise-level AUC gain.
    class_weight_options: list[str | None] = Field(
        default_factory=lambda: [None, "balanced", "balanced_subsample"]
    )


class GridSearchConfig(BaseModel):
    """Span (in each direction) used to build a focused grid around the
    RandomizedSearchCV winner, e.g. ``n_estimators_span=100`` with a best
    value of 400 explores {300, 400, 500}."""

    cv_folds: int = Field(gt=1)
    cv_repeats: int = Field(ge=1, default=1)
    n_estimators_span: int = Field(gt=0)
    max_depth_span: int = Field(gt=0)
    min_samples_split_span: int = Field(gt=0)
    min_samples_leaf_span: int = Field(gt=0)


class SearchConfig(BaseModel):
    scoring: str
    randomized: RandomizedSearchConfig
    grid: GridSearchConfig


class RepeatedCVConfig(BaseModel):
    n_splits: int = Field(gt=1)
    n_repeats: int = Field(gt=0)


class ModelEvaluationConfig(BaseModel):
    decision_threshold: float = Field(gt=0, lt=1, default=0.5)


class ModelReportsConfig(BaseModel):
    figures_dir: str
    metrics_report_path: str
    cv_results_path: str
    training_config_snapshot_path: str


class ModelArtifactsConfig(BaseModel):
    model_dir: str
    best_model_filename: str
    baseline_model_filename: str
    randomized_search_path: str
    grid_search_path: str


class ModelTrainingConfig(ResolvableConfig):
    """Root configuration object for the Model Development (Module 2) pipeline."""

    seed: int
    data: ModelDataConfig
    model: RandomForestBaselineConfig
    search: SearchConfig
    cv: RepeatedCVConfig
    evaluation: ModelEvaluationConfig
    reports: ModelReportsConfig
    artifacts: ModelArtifactsConfig

    @property
    def best_model_path(self) -> Path:
        """Absolute path to the persisted tuned best model (``best_random_forest.pkl``)."""
        return self.resolve(self.artifacts.model_dir) / self.artifacts.best_model_filename

    @property
    def baseline_model_path(self) -> Path:
        """Absolute path to the persisted untuned baseline model.

        Kept as a separate, deliberately imperfect model (real, non-zero
        errors — see README) alongside the tuned best model, since this
        dataset's near-perfect learnability leaves the tuned model with
        almost no prediction uncertainty for later modules to work with.
        """
        return self.resolve(self.artifacts.model_dir) / self.artifacts.baseline_model_filename


def load_model_training_config(
    config_path: str | Path, project_root: str | Path | None = None
) -> ModelTrainingConfig:
    """Load and validate the Model Development configuration.

    Args:
        config_path: Path to the YAML configuration file.
        project_root: Directory that relative paths inside the config are
            resolved against. Defaults to the parent of the config file's
            parent directory.

    Returns:
        A validated :class:`ModelTrainingConfig` instance.

    Raises:
        ConfigError: If the file is missing, is not valid YAML, or fails
            schema validation.
    """
    raw, resolved_root = _load_yaml_mapping(config_path, project_root)

    try:
        config = ModelTrainingConfig(**raw, project_root=resolved_root)
    except Exception as exc:
        raise ConfigError(f"Configuration validation failed for {config_path}: {exc}") from exc

    logger.info("Loaded configuration from %s (project_root=%s)", config_path, resolved_root)
    return config


# ---------------------------------------------------------------------------
# Probability Calibration (Module 3) configuration
# ---------------------------------------------------------------------------


class CalibrationDataConfig(BaseModel):
    processed_dir: str
    val_file: str
    test_file: str
    target_column: str


class CalibrationModelConfig(BaseModel):
    """Path to the already-fitted model to calibrate.

    Deliberately points at the untuned baseline model, not the fully tuned
    one: a model with 100% accuracy and near-0/1 probabilities has nothing
    genuine left to calibrate (see README, Module 2).
    """

    base_model_path: str


class CalibrationMethodsConfig(BaseModel):
    methods: list[str] = ["sigmoid", "isotonic"]
    n_bins: int = Field(gt=1, default=10)


class CalibrationReportsConfig(BaseModel):
    figures_dir: str
    calibration_report_path: str


class CalibrationArtifactsConfig(BaseModel):
    model_dir: str
    best_calibrated_model_filename: str
    sigmoid_model_filename: str
    isotonic_model_filename: str


class CalibrationConfig(ResolvableConfig):
    """Root configuration object for the Probability Calibration (Module 3) pipeline."""

    seed: int
    data: CalibrationDataConfig
    model: CalibrationModelConfig
    calibration: CalibrationMethodsConfig
    reports: CalibrationReportsConfig
    artifacts: CalibrationArtifactsConfig

    @property
    def base_model_path(self) -> Path:
        """Absolute path to the already-fitted model being calibrated."""
        return self.resolve(self.model.base_model_path)

    @property
    def best_calibrated_model_path(self) -> Path:
        """Absolute path to the persisted best calibrated model."""
        model_dir = self.resolve(self.artifacts.model_dir)
        return model_dir / self.artifacts.best_calibrated_model_filename


def load_calibration_config(
    config_path: str | Path, project_root: str | Path | None = None
) -> CalibrationConfig:
    """Load and validate the Probability Calibration configuration.

    Args:
        config_path: Path to the YAML configuration file.
        project_root: Directory that relative paths inside the config are
            resolved against. Defaults to the parent of the config file's
            parent directory.

    Returns:
        A validated :class:`CalibrationConfig` instance.

    Raises:
        ConfigError: If the file is missing, is not valid YAML, or fails
            schema validation.
    """
    raw, resolved_root = _load_yaml_mapping(config_path, project_root)

    try:
        config = CalibrationConfig(**raw, project_root=resolved_root)
    except Exception as exc:
        raise ConfigError(f"Configuration validation failed for {config_path}: {exc}") from exc

    logger.info("Loaded configuration from %s (project_root=%s)", config_path, resolved_root)
    return config


# ---------------------------------------------------------------------------
# Uncertainty Estimation (Module 4) configuration
# ---------------------------------------------------------------------------


class UncertaintyDataConfig(BaseModel):
    processed_dir: str
    val_file: str
    test_file: str
    target_column: str


class UncertaintyModelConfig(BaseModel):
    """Path to the calibrated model to analyze (Module 3's output)."""

    calibrated_model_path: str


class UncertaintyMeasuresConfig(BaseModel):
    n_confidence_tiers: int = Field(gt=1, default=5)
    n_risk_coverage_thresholds: int = Field(gt=1, default=100)
    entropy_base: float | None = None  # None = natural log (nats); e.g. 2 for bits


class ThresholdPolicyConfig(BaseModel):
    """Risk budgets (as a multiple of the model's overall error rate) used to
    data-drive the Automatic / Human / Senior-expert decision thresholds.
    """

    auto_risk_factor: float = Field(gt=0, default=0.5)
    human_risk_factor: float = Field(gt=0, default=1.0)
    # Must match loan_ai.human_ai's CostModelConfig (configs/human_ai_*.yaml) --
    # used to derive a cost-minimizing classification threshold instead of the
    # arbitrary 0.5 default (see loan_ai.uncertainty.thresholds.find_optimal_threshold).
    cost_false_approval: float = Field(gt=0, default=5.0)
    cost_false_rejection: float = Field(gt=0, default=1.0)


class UncertaintyReportsConfig(BaseModel):
    figures_dir: str
    confidence_scores_path: str
    uncertainty_scores_path: str
    risk_coverage_results_path: str
    thresholds_path: str
    report_path: str


class UncertaintyConfig(ResolvableConfig):
    """Root configuration object for the Uncertainty Estimation (Module 4) pipeline."""

    seed: int
    data: UncertaintyDataConfig
    model: UncertaintyModelConfig
    uncertainty: UncertaintyMeasuresConfig
    thresholds: ThresholdPolicyConfig
    reports: UncertaintyReportsConfig

    @property
    def calibrated_model_path(self) -> Path:
        """Absolute path to the calibrated model being analyzed."""
        return self.resolve(self.model.calibrated_model_path)


def load_uncertainty_config(
    config_path: str | Path, project_root: str | Path | None = None
) -> UncertaintyConfig:
    """Load and validate the Uncertainty Estimation configuration.

    Args:
        config_path: Path to the YAML configuration file.
        project_root: Directory that relative paths inside the config are
            resolved against. Defaults to the parent of the config file's
            parent directory.

    Returns:
        A validated :class:`UncertaintyConfig` instance.

    Raises:
        ConfigError: If the file is missing, is not valid YAML, or fails
            schema validation.
    """
    raw, resolved_root = _load_yaml_mapping(config_path, project_root)

    try:
        config = UncertaintyConfig(**raw, project_root=resolved_root)
    except Exception as exc:
        raise ConfigError(f"Configuration validation failed for {config_path}: {exc}") from exc

    logger.info("Loaded configuration from %s (project_root=%s)", config_path, resolved_root)
    return config


# ---------------------------------------------------------------------------
# Explainable AI (Module 6) configuration
# ---------------------------------------------------------------------------


class XAIDataConfig(BaseModel):
    processed_dir: str
    test_file: str
    target_column: str
    # Path to the Module 1 config used to build processed_dir -- re-run
    # (load -> clean -> split, never re-fit) to recover the RAW applicant
    # fields for the test split, which the processed CSVs no longer carry
    # (they're already scaled/encoded). Deterministic given the same seed,
    # so it reproduces the exact same rows as processed_dir/test_file.
    raw_config_path: str


class XAIModelConfig(BaseModel):
    """Paths to the final production model and the fitted preprocessing pipeline.

    Both are required: the model for predictions/SHAP, the pipeline to turn
    raw, human-readable applicant fields (income, loan amount, ...) into the
    processed feature space the model was trained on — what makes
    counterfactual/what-if analysis operate on variables a person actually
    understands, rather than scaled/encoded columns.
    """

    calibrated_model_path: str
    pipeline_path: str
    target_encoder_path: str


class GlobalExplanationsConfig(BaseModel):
    """Sample sizes for global analyses -- kept well below full-dataset size
    since SHAP (and especially SHAP interaction values) scales with both
    sample count and tree count."""

    n_background_samples: int = Field(gt=0, default=200)
    n_pdp_ice_samples: int = Field(gt=0, default=100)
    pdp_ice_grid_resolution: int = Field(gt=1, default=20)
    top_n_features: int = Field(gt=0, default=10)


class LocalExplanationsConfig(BaseModel):
    top_k_features: int = Field(gt=0, default=5)


class CounterfactualConfig(BaseModel):
    """Search parameters for minimal-change recourse recommendations."""

    actionable_features: list[str] = Field(
        default_factory=lambda: [
            "income_annum",
            "loan_amount",
            "loan_term",
            "residential_assets_value",
            "commercial_assets_value",
            "luxury_assets_value",
            "bank_asset_value",
        ]
    )
    target_probability_margin: float = Field(gt=0, default=0.05)
    max_relative_change: float = Field(gt=0, le=5.0, default=1.0)
    search_tolerance: float = Field(gt=0, default=0.01)
    max_search_iterations: int = Field(gt=0, default=40)


class InteractionsConfig(BaseModel):
    n_interaction_samples: int = Field(gt=0, default=80)
    top_n_pairs: int = Field(gt=0, default=10)


class XAIExampleSelectionConfig(BaseModel):
    """How many illustrative test-set applicants to generate full local
    explanations + counterfactuals for, in the persisted reports."""

    n_examples: int = Field(gt=0, default=4)


class XAIReportsConfig(BaseModel):
    figures_dir: str
    global_importance_path: str
    global_report_path: str
    individual_report_path: str
    counterfactual_report_path: str
    interactions_report_path: str


class XAIConfig(ResolvableConfig):
    """Root configuration object for the Explainable AI (Module 6) pipeline."""

    seed: int
    data: XAIDataConfig
    model: XAIModelConfig
    global_explanations: GlobalExplanationsConfig
    local_explanations: LocalExplanationsConfig
    counterfactual: CounterfactualConfig
    interactions: InteractionsConfig
    examples: XAIExampleSelectionConfig
    reports: XAIReportsConfig

    @property
    def calibrated_model_path(self) -> Path:
        """Absolute path to the final production model being explained."""
        return self.resolve(self.model.calibrated_model_path)

    @property
    def pipeline_path(self) -> Path:
        """Absolute path to the fitted preprocessing pipeline."""
        return self.resolve(self.model.pipeline_path)

    @property
    def target_encoder_path(self) -> Path:
        """Absolute path to the fitted target encoder (decodes 0/1 -> labels)."""
        return self.resolve(self.model.target_encoder_path)


def load_xai_config(config_path: str | Path, project_root: str | Path | None = None) -> XAIConfig:
    """Load and validate the Explainable AI configuration.

    Args:
        config_path: Path to the YAML configuration file.
        project_root: Directory that relative paths inside the config are
            resolved against. Defaults to the parent of the config file's
            parent directory.

    Returns:
        A validated :class:`XAIConfig` instance.

    Raises:
        ConfigError: If the file is missing, is not valid YAML, or fails
            schema validation.
    """
    raw, resolved_root = _load_yaml_mapping(config_path, project_root)

    try:
        config = XAIConfig(**raw, project_root=resolved_root)
    except Exception as exc:
        raise ConfigError(f"Configuration validation failed for {config_path}: {exc}") from exc

    logger.info("Loaded configuration from %s (project_root=%s)", config_path, resolved_root)
    return config


# ---------------------------------------------------------------------------
# AI Decision Assistant (Module 7) configuration
# ---------------------------------------------------------------------------


class BankPolicyConfig(BaseModel):
    """One configurable bank policy rule, evaluated against a raw applicant.

    ``metric`` must be one of the named metrics implemented in
    ``loan_ai/assistant/business_rules.py`` (e.g. ``"loan_to_income_ratio"``)
    -- a fixed vocabulary rather than an arbitrary expression, so policy
    config can't accidentally execute arbitrary code.
    """

    name: str
    description: str
    metric: str
    operator: str = Field(pattern="^(min|max)$")
    threshold: float
    severity: str = Field(pattern="^(warning|blocking)$", default="warning")


class AssistantConfig(ResolvableConfig):
    """Root configuration object for the AI Decision Assistant (Module 7).

    References the existing Module 6 (XAI) and Module 5 (Human-AI) configs
    rather than duplicating their fields -- the assistant is a thin
    orchestration layer over already-validated pipelines, never a second
    source of truth for model/pipeline paths.
    """

    seed: int
    xai_config_path: str
    human_ai_config_path: str
    bank_policies: list[BankPolicyConfig]
    memory_max_turns: int = Field(gt=0, default=20)


def load_assistant_config(
    config_path: str | Path, project_root: str | Path | None = None
) -> AssistantConfig:
    """Load and validate the AI Decision Assistant configuration.

    Args:
        config_path: Path to the YAML configuration file.
        project_root: Directory that relative paths inside the config are
            resolved against. Defaults to the parent of the config file's
            parent directory.

    Returns:
        A validated :class:`AssistantConfig` instance.

    Raises:
        ConfigError: If the file is missing, is not valid YAML, or fails
            schema validation.
    """
    raw, resolved_root = _load_yaml_mapping(config_path, project_root)

    try:
        config = AssistantConfig(**raw, project_root=resolved_root)
    except Exception as exc:
        raise ConfigError(f"Configuration validation failed for {config_path}: {exc}") from exc

    logger.info("Loaded configuration from %s (project_root=%s)", config_path, resolved_root)
    return config


# ---------------------------------------------------------------------------
# Dashboard (Module 8) configuration
# ---------------------------------------------------------------------------


class DashboardConfig(ResolvableConfig):
    """Root configuration object for the Streamlit dashboard (Module 8).

    References every upstream module's config rather than duplicating
    report/artifact paths -- the dashboard is a pure presentation layer, it
    never re-derives a path that some other module's config already owns.
    """

    seed: int
    assistant_config_path: str
    model_training_config_path: str
    calibration_config_path: str
    uncertainty_config_path: str
    app_title: str = "Trustworthy Human-AI Loan Decision Support System"
    model_version_label: str = "Stage B (no-cibil_score, extended features)"


def load_dashboard_config(
    config_path: str | Path, project_root: str | Path | None = None
) -> DashboardConfig:
    """Load and validate the dashboard configuration.

    Args:
        config_path: Path to the YAML configuration file.
        project_root: Directory that relative paths inside the config are
            resolved against. Defaults to the parent of the config file's
            parent directory.

    Returns:
        A validated :class:`DashboardConfig` instance.

    Raises:
        ConfigError: If the file is missing, is not valid YAML, or fails
            schema validation.
    """
    raw, resolved_root = _load_yaml_mapping(config_path, project_root)

    try:
        config = DashboardConfig(**raw, project_root=resolved_root)
    except Exception as exc:
        raise ConfigError(f"Configuration validation failed for {config_path}: {exc}") from exc

    logger.info("Loaded configuration from %s (project_root=%s)", config_path, resolved_root)
    return config


# ---------------------------------------------------------------------------
# Human-AI Collaboration (Module 5) configuration
# ---------------------------------------------------------------------------


class HumanAIDataConfig(BaseModel):
    processed_dir: str
    val_file: str
    test_file: str
    target_column: str


class HumanAIModelConfig(BaseModel):
    """Path to the calibrated model to route decisions for (Module 3's output)."""

    calibrated_model_path: str


class HumanAIUncertaintyConfig(BaseModel):
    entropy_base: float | None = None  # None = natural log (nats); e.g. 2 for bits


class CostModelConfig(BaseModel):
    """Expected-cost parameters for the four candidate actions.

    Units are arbitrary ("cost points"), not currency — what matters is the
    *ratio* between them, since only the ratio affects which action
    minimizes expected cost. Defaults encode a plausible credit-risk
    intuition: a false approval (bad loan approved) is materially worse
    than a false rejection (good applicant turned away), and escalation
    to a senior expert costs more analyst time than a standard review.
    """

    cost_false_approval: float = Field(gt=0, default=5.0)
    cost_false_rejection: float = Field(gt=0, default=1.0)
    cost_human_review: float = Field(gt=0, default=0.3)
    cost_senior_review: float = Field(gt=0, default=0.6)


class BusinessRulesConfig(BaseModel):
    """Escalation floors: safety rails that can only push a decision toward
    *more* human involvement than pure cost-minimization would choose,
    never less. See ``loan_ai/human_ai/routing_rules.py``.
    """

    max_auto_uncertainty: float = Field(gt=0, le=1, default=0.35)
    max_auto_voting_disagreement: float = Field(gt=0, le=0.5, default=0.15)
    high_exposure_quantile: float = Field(gt=0, lt=1, default=0.9)
    max_auto_ece: float = Field(gt=0, le=1, default=0.15)


class SimulationConfig(BaseModel):
    """Parameters for the alternative routing policies compared in Step 4.

    ``assumed_human_accuracy`` is a documented modeling assumption (this
    dataset has no real human-review outcomes to measure against) used only
    to report an illustrative accuracy for policies that route samples to a
    human; it never affects the adaptive router's own decisions.
    """

    assumed_human_accuracy: float = Field(gt=0, le=1, default=0.95)
    confidence_threshold: float = Field(gt=0.5, lt=1, default=0.7)


class HumanAIReportsConfig(BaseModel):
    figures_dir: str
    routing_results_path: str
    automation_statistics_path: str
    decision_summary_path: str
    report_path: str


class HumanAIConfig(ResolvableConfig):
    """Root configuration object for the Human-AI Collaboration (Module 5) pipeline."""

    seed: int
    data: HumanAIDataConfig
    model: HumanAIModelConfig
    uncertainty: HumanAIUncertaintyConfig
    cost_model: CostModelConfig
    business_rules: BusinessRulesConfig
    simulation: SimulationConfig
    reports: HumanAIReportsConfig

    @property
    def calibrated_model_path(self) -> Path:
        """Absolute path to the calibrated model being routed."""
        return self.resolve(self.model.calibrated_model_path)


def load_human_ai_config(
    config_path: str | Path, project_root: str | Path | None = None
) -> HumanAIConfig:
    """Load and validate the Human-AI Collaboration configuration.

    Args:
        config_path: Path to the YAML configuration file.
        project_root: Directory that relative paths inside the config are
            resolved against. Defaults to the parent of the config file's
            parent directory.

    Returns:
        A validated :class:`HumanAIConfig` instance.

    Raises:
        ConfigError: If the file is missing, is not valid YAML, or fails
            schema validation.
    """
    raw, resolved_root = _load_yaml_mapping(config_path, project_root)

    try:
        config = HumanAIConfig(**raw, project_root=resolved_root)
    except Exception as exc:
        raise ConfigError(f"Configuration validation failed for {config_path}: {exc}") from exc

    logger.info("Loaded configuration from %s (project_root=%s)", config_path, resolved_root)
    return config
