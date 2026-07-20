"""End-to-end page tests using ``streamlit.testing.v1.AppTest``.

Each test defines a self-contained script function (all imports inside the
function body, per ``AppTest.from_function``'s requirement) that sets up
session state and renders exactly one page. These exercise the real Stage
B model artifacts on disk -- not synthetic data -- since the dashboard is a
presentation layer over the already-validated pipeline, and there is
nothing meaningful to fake here.
"""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

_DEFAULT_TIMEOUT = 180


def test_home_page_renders_without_exceptions() -> None:
    def script() -> None:
        import sys

        sys.path.insert(0, r"C:\Users\elias\OneDrive\Desktop\Industry Immersion\ML project")
        from loan_ai.dashboard import state
        from loan_ai.dashboard.pages import home

        state.init_session_state()
        home.render()

    at = AppTest.from_function(script, default_timeout=_DEFAULT_TIMEOUT)
    at.run()

    assert not at.exception
    assert len(at.markdown) > 0


def test_prediction_page_renders_form_without_applicant() -> None:
    def script() -> None:
        import sys

        sys.path.insert(0, r"C:\Users\elias\OneDrive\Desktop\Industry Immersion\ML project")
        from loan_ai.dashboard import state
        from loan_ai.dashboard.pages import prediction

        state.init_session_state()
        prediction.render()

    at = AppTest.from_function(script, default_timeout=_DEFAULT_TIMEOUT)
    at.run()

    assert not at.exception
    assert len(at.number_input) > 0


def test_prediction_page_form_submission_produces_a_decision() -> None:
    def script() -> None:
        import sys

        sys.path.insert(0, r"C:\Users\elias\OneDrive\Desktop\Industry Immersion\ML project")
        from loan_ai.dashboard import state
        from loan_ai.dashboard.pages import prediction

        state.init_session_state()
        prediction.render()

    at = AppTest.from_function(script, default_timeout=_DEFAULT_TIMEOUT)
    at.run()
    assert not at.exception

    at.button[0].click().run()

    assert not at.exception
    assert any("Decision" in md.value for md in at.markdown)


def test_explanation_page_without_applicant_shows_warning() -> None:
    def script() -> None:
        import sys

        sys.path.insert(0, r"C:\Users\elias\OneDrive\Desktop\Industry Immersion\ML project")
        from loan_ai.dashboard import state
        from loan_ai.dashboard.pages import explanations

        state.init_session_state()
        explanations.render()

    at = AppTest.from_function(script, default_timeout=_DEFAULT_TIMEOUT)
    at.run()

    assert not at.exception
    assert len(at.warning) == 1


def test_explanation_page_with_applicant_renders_shap_and_counterfactual() -> None:
    def script() -> None:
        import sys

        sys.path.insert(0, r"C:\Users\elias\OneDrive\Desktop\Industry Immersion\ML project")
        from loan_ai.dashboard import state
        from loan_ai.dashboard.pages import explanations

        state.init_session_state()
        state.set_active_applicant(
            {
                "no_of_dependents": 2,
                "income_annum": 5_000_000,
                "loan_amount": 15_000_000,
                "loan_term": 10,
                "residential_assets_value": 4_000_000,
                "commercial_assets_value": 2_000_000,
                "luxury_assets_value": 1_000_000,
                "bank_asset_value": 3_000_000,
                "education": "Graduate",
                "self_employed": "No",
            }
        )
        explanations.render()

    at = AppTest.from_function(script, default_timeout=_DEFAULT_TIMEOUT)
    at.run()

    assert not at.exception
    assert len(at.warning) == 0


def test_uncertainty_page_with_applicant_renders_gauges_and_population_charts() -> None:
    def script() -> None:
        import sys

        sys.path.insert(0, r"C:\Users\elias\OneDrive\Desktop\Industry Immersion\ML project")
        from loan_ai.dashboard import state
        from loan_ai.dashboard.pages import uncertainty

        state.init_session_state()
        state.set_active_applicant(
            {
                "no_of_dependents": 2,
                "income_annum": 5_000_000,
                "loan_amount": 15_000_000,
                "loan_term": 10,
                "residential_assets_value": 4_000_000,
                "commercial_assets_value": 2_000_000,
                "luxury_assets_value": 1_000_000,
                "bank_asset_value": 3_000_000,
                "education": "Graduate",
                "self_employed": "No",
            }
        )
        uncertainty.render()

    at = AppTest.from_function(script, default_timeout=_DEFAULT_TIMEOUT)
    at.run()

    assert not at.exception


def test_human_review_page_shows_empty_state_with_no_session_predictions() -> None:
    def script() -> None:
        import sys

        sys.path.insert(0, r"C:\Users\elias\OneDrive\Desktop\Industry Immersion\ML project")
        import streamlit as st

        from loan_ai.dashboard import state
        from loan_ai.dashboard.pages import human_review

        state.init_session_state()
        # AppTest.from_function does not guarantee a clean session_state across
        # sequential instances within the same pytest process (observed leakage
        # from earlier tests' predictions) -- force the empty state explicitly
        # rather than relying on that isolation.
        st.session_state[state.PREDICTION_HISTORY] = []
        human_review.render()

    at = AppTest.from_function(script, default_timeout=_DEFAULT_TIMEOUT)
    at.run()

    assert not at.exception
    assert len(at.dataframe) == 0
    assert len(at.info) >= 1


def test_human_review_page_renders_queue_from_session_predictions() -> None:
    def script() -> None:
        import sys

        sys.path.insert(0, r"C:\Users\elias\OneDrive\Desktop\Industry Immersion\ML project")
        from loan_ai.dashboard import state
        from loan_ai.dashboard.pages import human_review

        state.init_session_state()
        state.record_prediction(
            {
                "no_of_dependents": 2,
                "income_annum": 5_000_000,
                "loan_amount": 15_000_000,
                "loan_term": 10,
                "residential_assets_value": 4_000_000,
                "commercial_assets_value": 2_000_000,
                "luxury_assets_value": 1_000_000,
                "bank_asset_value": 3_000_000,
                "education": "Graduate",
                "self_employed": "No",
            },
            {
                "prediction": "Rejected",
                "proba_approve": 0.4,
                "confidence": 0.55,
                "trust_score": 0.5,
                "uncertainty_score": 0.7,
                "decision_state": "Human Review",
                "min_expected_cost": 0.3,
                "triggered_business_rules": [],
            },
        )
        human_review.render()

    at = AppTest.from_function(script, default_timeout=_DEFAULT_TIMEOUT)
    at.run()

    assert not at.exception
    assert len(at.dataframe) >= 1


def test_assistant_page_chat_flow_via_suggested_question() -> None:
    def script() -> None:
        import sys

        sys.path.insert(0, r"C:\Users\elias\OneDrive\Desktop\Industry Immersion\ML project")
        from loan_ai.dashboard import state
        from loan_ai.dashboard.pages import assistant

        state.init_session_state()
        state.set_active_applicant(
            {
                "no_of_dependents": 2,
                "income_annum": 5_000_000,
                "loan_amount": 15_000_000,
                "loan_term": 10,
                "residential_assets_value": 4_000_000,
                "commercial_assets_value": 2_000_000,
                "luxury_assets_value": 1_000_000,
                "bank_asset_value": 3_000_000,
                "education": "Graduate",
                "self_employed": "No",
            }
        )
        assistant.render()

    at = AppTest.from_function(script, default_timeout=_DEFAULT_TIMEOUT)
    at.run()
    assert not at.exception

    # Click the first suggested question button (skip index 0, which may be
    # a form/nav button if present) -- assert the chat transcript grew.
    suggested_buttons = [b for b in at.button if b.label in {
        "Why was this application rejected?",
        "Which features contributed the most?",
        "What is the trust score?",
        "Why was this application sent to a human expert?",
        "What could the applicant improve?",
        "Summarize the decision.",
    }]
    assert len(suggested_buttons) == 6

    suggested_buttons[0].click().run()

    assert not at.exception
    assert len(at.chat_message) >= 2


def test_full_app_navigation_reaches_every_page() -> None:
    """Smoke-test the real entry point (app.py) via st.navigation, not per-page scripts."""
    at = AppTest.from_file(
        r"C:\Users\elias\OneDrive\Desktop\Industry Immersion\ML project\loan_ai\dashboard\app.py",
        default_timeout=_DEFAULT_TIMEOUT,
    )
    at.run()

    assert not at.exception
    assert len(at.sidebar.markdown) > 0 or len(at.markdown) > 0
