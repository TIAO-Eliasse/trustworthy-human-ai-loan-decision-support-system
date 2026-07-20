from __future__ import annotations

import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from loan_ai.human_ai.decision_policy import DECISION_STATE_LABELS
from loan_ai.human_ai.router import (
    LOAN_AMOUNT_COLUMN,
    build_routing_results_table,
    compute_exposure_threshold,
    route,
)
from loan_ai.utils.config import BusinessRulesConfig, CostModelConfig


@pytest.fixture
def fitted_rf_and_data() -> tuple[RandomForestClassifier, pd.DataFrame, pd.Series]:
    X, y = make_classification(n_samples=200, n_features=5, weights=[0.6, 0.4], random_state=0)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    df[LOAN_AMOUNT_COLUMN] = abs(X[:, 0]) * 1_000_000
    rf = RandomForestClassifier(n_estimators=25, random_state=0).fit(df, y)
    return rf, df, pd.Series(y)


@pytest.fixture
def cost_config() -> CostModelConfig:
    return CostModelConfig(
        cost_false_approval=5.0,
        cost_false_rejection=1.0,
        cost_human_review=0.3,
        cost_senior_review=0.6,
    )


@pytest.fixture
def business_config() -> BusinessRulesConfig:
    return BusinessRulesConfig(
        max_auto_uncertainty=0.35,
        max_auto_voting_disagreement=0.15,
        high_exposure_quantile=0.9,
        max_auto_ece=0.15,
    )


def test_compute_exposure_threshold_is_a_quantile_of_loan_amount() -> None:
    X_val = pd.DataFrame({LOAN_AMOUNT_COLUMN: [1.0, 2.0, 3.0, 4.0, 5.0]})

    threshold = compute_exposure_threshold(X_val, quantile=0.8)

    assert threshold == pytest.approx(X_val[LOAN_AMOUNT_COLUMN].quantile(0.8))


def test_route_produces_one_decision_per_sample(
    fitted_rf_and_data, cost_config: CostModelConfig, business_config: BusinessRulesConfig
) -> None:
    rf, X, y = fitted_rf_and_data
    exposure_threshold = compute_exposure_threshold(X, 0.9)

    routed = route(
        model=rf,
        rf=rf,
        X=X,
        y=y,
        entropy_base=None,
        exposure_threshold=exposure_threshold,
        cost_config=cost_config,
        business_config=business_config,
    )

    assert len(routed.decision.decision_state) == len(X)
    assert set(routed.decision.decision_state) <= set(DECISION_STATE_LABELS)
    assert "ece" in routed.calibration_check


def test_build_routing_results_table_has_expected_columns(
    fitted_rf_and_data, cost_config: CostModelConfig, business_config: BusinessRulesConfig
) -> None:
    rf, X, y = fitted_rf_and_data
    exposure_threshold = compute_exposure_threshold(X, 0.9)
    routed = route(
        model=rf,
        rf=rf,
        X=X,
        y=y,
        entropy_base=None,
        exposure_threshold=exposure_threshold,
        cost_config=cost_config,
        business_config=business_config,
    )

    table = build_routing_results_table(X, routed)

    assert len(table) == len(X)
    expected_columns = {
        "loan_amount",
        "true_label",
        "predicted_class",
        "predicted_proba_reject",
        "expected_cost_approve",
        "expected_cost_reject",
        "expected_cost_human",
        "expected_cost_senior",
        "cost_minimizing_action",
        "business_rule_floor",
        "decision_state",
    }
    assert expected_columns <= set(table.columns)
