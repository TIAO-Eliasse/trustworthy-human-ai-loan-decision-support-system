"""Module 6: Explainable AI.

A reusable XAI engine built on top of the final production model (Module
3's calibrated model) and its fitted preprocessing pipeline (Module 1).
``explainer.py`` is the single facade every other submodule (global/local
explanations, counterfactual, what-if, interactions, natural language)
builds on, so there is exactly one place that knows how to go from a raw
applicant record to a prediction, an uncertainty profile, and SHAP values.
"""
