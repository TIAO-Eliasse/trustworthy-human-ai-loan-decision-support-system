"""Input forms: the new-applicant form (Loan Prediction) and the What-If
override form (Decision Explanation). Both use ``st.form`` so widget
interaction never triggers a rerun/recompute until the user explicitly
submits -- minimizing page reloads and avoiding partial-input computation.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

_EDUCATION_OPTIONS = ["Graduate", "Not Graduate"]
_SELF_EMPLOYED_OPTIONS = ["No", "Yes"]


def applicant_form(defaults: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Render the new-applicant intake form. Returns the raw applicant dict on submit, else None."""
    defaults = defaults or {}

    with st.form("applicant_form", clear_on_submit=False):
        st.markdown("#### Applicant Information")
        col1, col2, col3 = st.columns(3)
        with col1:
            no_of_dependents = st.number_input(
                "Number of dependents",
                min_value=0,
                max_value=20,
                value=int(defaults.get("no_of_dependents", 0)),
            )
        with col2:
            education = st.selectbox(
                "Education",
                _EDUCATION_OPTIONS,
                index=_EDUCATION_OPTIONS.index(defaults.get("education", "Graduate")),
            )
        with col3:
            self_employed = st.selectbox(
                "Self-employed",
                _SELF_EMPLOYED_OPTIONS,
                index=_SELF_EMPLOYED_OPTIONS.index(defaults.get("self_employed", "No")),
            )

        st.markdown("#### Loan Information")
        col1, col2 = st.columns(2)
        with col1:
            loan_amount = st.number_input(
                "Loan amount requested",
                min_value=0,
                value=int(defaults.get("loan_amount", 10_000_000)),
                step=100_000,
            )
        with col2:
            loan_term = st.number_input(
                "Loan term (years)",
                min_value=1,
                max_value=40,
                value=int(defaults.get("loan_term", 10)),
            )

        st.markdown("#### Financial Information")
        col1, col2 = st.columns(2)
        with col1:
            income_annum = st.number_input(
                "Annual income",
                min_value=0,
                value=int(defaults.get("income_annum", 5_000_000)),
                step=100_000,
            )
            residential_assets_value = st.number_input(
                "Residential assets value",
                min_value=0,
                value=int(defaults.get("residential_assets_value", 3_000_000)),
                step=100_000,
            )
            commercial_assets_value = st.number_input(
                "Commercial assets value",
                min_value=0,
                value=int(defaults.get("commercial_assets_value", 1_000_000)),
                step=100_000,
            )
        with col2:
            luxury_assets_value = st.number_input(
                "Luxury assets value",
                min_value=0,
                value=int(defaults.get("luxury_assets_value", 1_000_000)),
                step=100_000,
            )
            bank_asset_value = st.number_input(
                "Bank assets value",
                min_value=0,
                value=int(defaults.get("bank_asset_value", 2_000_000)),
                step=100_000,
            )

        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

    if not submitted:
        return None

    return {
        "no_of_dependents": no_of_dependents,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value,
        "education": education,
        "self_employed": self_employed,
    }


def what_if_form(raw_applicant: dict[str, Any]) -> dict[str, Any] | None:
    """Render sliders for the applicant's numeric fields.

    Returns changed fields on submit, else None.
    """
    with st.form("what_if_form"):
        st.caption("Adjust any field, then run the simulation. Only changed fields are applied.")
        col1, col2 = st.columns(2)
        with col1:
            income_annum = st.slider(
                "Annual income",
                min_value=0,
                max_value=int(raw_applicant["income_annum"] * 3 + 1_000_000),
                value=int(raw_applicant["income_annum"]),
                step=100_000,
            )
            loan_amount = st.slider(
                "Loan amount",
                min_value=0,
                max_value=int(raw_applicant["loan_amount"] * 3 + 1_000_000),
                value=int(raw_applicant["loan_amount"]),
                step=100_000,
            )
            loan_term = st.slider(
                "Loan term (years)",
                min_value=1,
                max_value=40,
                value=int(raw_applicant["loan_term"]),
            )
        with col2:
            residential_assets_value = st.slider(
                "Residential assets",
                min_value=0,
                max_value=int(raw_applicant["residential_assets_value"] * 3 + 1_000_000),
                value=int(raw_applicant["residential_assets_value"]),
                step=100_000,
            )
            bank_asset_value = st.slider(
                "Bank assets",
                min_value=0,
                max_value=int(raw_applicant["bank_asset_value"] * 3 + 1_000_000),
                value=int(raw_applicant["bank_asset_value"]),
                step=100_000,
            )

        submitted = st.form_submit_button("Run What-If Simulation", type="primary")

    if not submitted:
        return None

    candidate = {
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "residential_assets_value": residential_assets_value,
        "bank_asset_value": bank_asset_value,
    }
    return {field: value for field, value in candidate.items() if value != raw_applicant.get(field)}
