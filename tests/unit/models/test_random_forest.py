from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

from loan_ai.models.random_forest import build_baseline_random_forest, build_random_forest
from loan_ai.utils.config import RandomForestBaselineConfig


def test_build_random_forest_applies_seed_and_params() -> None:
    model = build_random_forest({"n_estimators": 50, "max_depth": 5}, seed=123)

    assert isinstance(model, RandomForestClassifier)
    assert model.n_estimators == 50
    assert model.max_depth == 5
    assert model.random_state == 123
    assert model.n_jobs == -1


def test_build_random_forest_seed_overrides_params_random_state() -> None:
    model = build_random_forest({"n_estimators": 10, "random_state": 999}, seed=7)

    assert model.random_state == 7


def test_build_baseline_random_forest_uses_config_defaults() -> None:
    config = RandomForestBaselineConfig()

    model = build_baseline_random_forest(config, seed=42)

    assert model.n_estimators == config.n_estimators
    assert model.max_features == config.max_features
    assert model.class_weight == config.class_weight
    assert model.random_state == 42
