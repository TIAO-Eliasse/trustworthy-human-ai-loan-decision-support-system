"""Bank policy rules: configurable, human-readable business rules a loan
officer can ask the assistant about (the "Loan Policy Tool" / "Bank
Policies" requirement).

Distinct from Module 5's cost-based business rules (which drive automated
*routing*): these are explanatory/compliance checks over an applicant's raw
fields, expressed in the same units a bank policy document would use (an
income threshold in rupees, a ratio cap), not the model's internal
scaled/encoded feature space. They never change the model's decision --
they inform the officer whether a decision also satisfies documented
policy, which can differ from what the model predicted.

Policy ``metric`` values are a fixed, named vocabulary (:data:`METRIC_FUNCTIONS`),
not an arbitrary expression -- config can select *which* metric and
threshold to check, but never execute arbitrary code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from loan_ai.utils.config import BankPolicyConfig

_ASSET_FIELDS = [
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]


def _total_assets(applicant: dict[str, Any]) -> float:
    return sum(float(applicant[field]) for field in _ASSET_FIELDS)


def _loan_to_income_ratio(applicant: dict[str, Any]) -> float:
    income = float(applicant["income_annum"])
    if income <= 0:
        return float("inf")
    return float(applicant["loan_amount"]) / income


def _collateral_coverage_ratio(applicant: dict[str, Any]) -> float:
    loan_amount = float(applicant["loan_amount"])
    if loan_amount <= 0:
        return float("inf")
    return _total_assets(applicant) / loan_amount


METRIC_FUNCTIONS: dict[str, Callable[[dict[str, Any]], float]] = {
    "income_annum": lambda a: float(a["income_annum"]),
    "loan_amount": lambda a: float(a["loan_amount"]),
    "loan_term": lambda a: float(a["loan_term"]),
    "no_of_dependents": lambda a: float(a["no_of_dependents"]),
    "total_assets_value": _total_assets,
    "loan_to_income_ratio": _loan_to_income_ratio,
    "collateral_coverage_ratio": _collateral_coverage_ratio,
}


def default_bank_policies() -> list[BankPolicyConfig]:
    """A reasonable default set of bank policies, also documented in
    ``configs/assistant_config.yaml``. Handy for tests and for constructing
    a :class:`BusinessRulesEngine` without loading a YAML file.
    """
    return [
        BankPolicyConfig(
            name="Minimum annual income",
            description="Applicant's annual income must be at least 1,000,000.",
            metric="income_annum",
            operator="min",
            threshold=1_000_000,
            severity="blocking",
        ),
        BankPolicyConfig(
            name="Minimum loan term",
            description=(
                "Loan term must be at least 2 years, to avoid an unsustainably "
                "short repayment window."
            ),
            metric="loan_term",
            operator="min",
            threshold=2,
            severity="warning",
        ),
        BankPolicyConfig(
            name="Maximum loan-to-income ratio",
            description="Requested loan amount must not exceed 10x annual income.",
            metric="loan_to_income_ratio",
            operator="max",
            threshold=10.0,
            severity="blocking",
        ),
        BankPolicyConfig(
            name="Minimum collateral coverage",
            description=(
                "Total declared assets must cover at least 20% of the requested loan amount."
            ),
            metric="collateral_coverage_ratio",
            operator="min",
            threshold=0.2,
            severity="warning",
        ),
    ]


@dataclass
class PolicyEvaluation:
    """Result of checking one applicant against one bank policy."""

    name: str
    description: str
    metric: str
    metric_value: float
    operator: str
    threshold: float
    passed: bool
    severity: str


class BusinessRulesEngine:
    """Evaluates an applicant's raw fields against every configured bank policy."""

    def __init__(self, policies: list[BankPolicyConfig]) -> None:
        unknown_metrics = {p.metric for p in policies} - set(METRIC_FUNCTIONS)
        if unknown_metrics:
            raise ValueError(f"Unknown policy metric(s): {sorted(unknown_metrics)}")
        self._policies = policies

    def evaluate(self, raw_applicant: dict[str, Any]) -> list[PolicyEvaluation]:
        """Check every configured policy against ``raw_applicant``.

        Args:
            raw_applicant: Raw applicant fields (see
                :data:`~loan_ai.xai.explainer.RAW_INPUT_COLUMNS`).

        Returns:
            One :class:`PolicyEvaluation` per configured policy, in
            configuration order.
        """
        results = []
        for policy in self._policies:
            value = METRIC_FUNCTIONS[policy.metric](raw_applicant)
            if policy.operator == "min":
                passed = value >= policy.threshold
            else:
                passed = value <= policy.threshold
            results.append(
                PolicyEvaluation(
                    name=policy.name,
                    description=policy.description,
                    metric=policy.metric,
                    metric_value=value,
                    operator=policy.operator,
                    threshold=policy.threshold,
                    passed=passed,
                    severity=policy.severity,
                )
            )
        return results
