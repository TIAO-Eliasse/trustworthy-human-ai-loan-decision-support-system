"""Custom exception hierarchy for the loan_ai package.

Using specific exception types (instead of bare Exception/ValueError) lets
callers catch precisely what they expect and lets logs/tests distinguish a
data problem from a config problem from a missing-file problem at a glance.
"""


class LoanAIError(Exception):
    """Base class for all loan_ai exceptions."""


class ConfigError(LoanAIError):
    """Raised when a configuration file is missing, malformed, or invalid."""


class DataLoadError(LoanAIError):
    """Raised when the raw dataset cannot be located or read."""


class DataValidationError(LoanAIError):
    """Raised when data fails a hard validation check that blocks processing."""


class DataSplitError(LoanAIError):
    """Raised when the train/validation/test split cannot be performed."""


class PipelineError(LoanAIError):
    """Raised when the preprocessing pipeline cannot be built, fit, or applied."""


class ModelTrainingError(LoanAIError):
    """Raised when model building, hyperparameter search, or fitting fails."""


class ModelEvaluationError(LoanAIError):
    """Raised when computing metrics or cross-validation results fails."""


class InferenceError(LoanAIError):
    """Raised when loading artifacts for or running inference fails."""


class CalibrationError(LoanAIError):
    """Raised when fitting, evaluating, or comparing calibrated models fails."""
