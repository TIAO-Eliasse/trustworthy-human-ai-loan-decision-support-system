"""Page 9: About -- project context, scope, and known limitations."""

from __future__ import annotations

import streamlit as st

from loan_ai.dashboard import utils


def render() -> None:
    st.title("About")

    dashboard_config = utils.get_dashboard_config()
    st.markdown(f"### {dashboard_config.app_title}")
    st.markdown(
        """
A research-grade, end-to-end AI system for loan approval decisions, built module by
module: Data Engineering, Random Forest Optimization, Probability Calibration,
Uncertainty Estimation, Human-AI Collaboration, Explainable AI, an LLM-agnostic AI
Decision Assistant, and this dashboard.

**Dataset**: Kaggle "Loan Approval Prediction" (`Loan_approval_dataset.csv`) --
synthetic/tutorial data, not real bank records. Every number in this dashboard is a
genuine computation over that dataset's held-out test split, but decisions here should
not be interpreted as reflecting real-world lending outcomes.
"""
    )

    st.markdown("#### Known limitations")
    st.markdown(
        """
- The official model (Stage B, without `cibil_score`) has a genuine, robustly-verified
  ROC-AUC ceiling of ~0.60 -- confirmed not to improve with more thorough hyperparameter
  search or additional engineered features (see the Feature Ablation Study in the
  project README). Automation rates are correspondingly conservative by design, not a bug.
- The AI Assistant (Module 7) is entirely template-based -- **no external LLM is
  integrated in this version**, by explicit design choice, so every answer is
  deterministic and traceable to a real computation.
- "Trust score", "risk band", and similar qualitative labels are documented composite
  heuristics (see `loan_ai/xai/explainer.py` and `loan_ai/assistant/tools.py`), not
  externally validated risk grades.
"""
    )

    st.markdown("#### Documentation")
    st.markdown(
        """
- [`docs/architecture.md`](../docs/architecture.md) -- overall system architecture
- [`docs/assistant_architecture.md`](../docs/assistant_architecture.md) -- AI Assistant design
- [`docs/dashboard_architecture.md`](../docs/dashboard_architecture.md) -- this dashboard's design
- [`docs/dashboard_user_guide.md`](../docs/dashboard_user_guide.md) -- how to use each page
- Full module-by-module writeup: the project `README.md`
"""
    )

    st.caption(
        "Built incrementally, module by module, with every claim traceable to real computed data."
    )
