"""Page 7: Model Performance -- system-wide model governance metrics.

Every metric and curve here is either loaded from an already-computed
report (Modules 2/3) or built natively from the already-persisted
per-sample test predictions -- the dashboard never re-trains or re-fits
anything.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from loan_ai.dashboard import state, utils
from loan_ai.dashboard.components.cards import kpi_row, section_title
from loan_ai.dashboard.components.charts import (
    calibration_curve_chart,
    confusion_matrix_chart,
    cv_score_distribution_chart,
    pr_curve_chart,
    roc_curve_chart,
)


def render() -> None:
    st.title("Model Performance")
    theme_mode = state.get_theme_mode()

    calibration_config = utils.get_calibration_config()
    calibration_report = utils.load_json_report(
        str(calibration_config.resolve(calibration_config.reports.calibration_report_path))
    )
    best_model_name = calibration_report["best_model_name"]
    metrics = calibration_report["results"][best_model_name]

    st.caption(f"Metrics shown for the selected final model: **{best_model_name}**")
    section_title("Classification Metrics")
    kpi_row(
        [
            ("Accuracy", f"{metrics['accuracy']:.1%}", None),
            ("Precision", f"{metrics['precision']:.1%}", None),
            ("Recall", f"{metrics['recall']:.1%}", None),
            ("F1 score", f"{metrics['f1_score']:.1%}", None),
        ]
    )
    kpi_row(
        [
            ("ROC-AUC", f"{metrics['roc_auc']:.3f}", None),
            ("PR-AUC", f"{metrics['pr_auc']:.3f}", None),
            ("ECE", f"{metrics['ece']:.4f}", "Expected Calibration Error"),
            ("Brier score", f"{metrics['brier_score']:.4f}", None),
        ]
    )

    scores = utils.get_uncertainty_scores()
    y_true = scores["true_label"].to_numpy()
    y_pred = scores["predicted_class"].to_numpy()
    y_proba = scores["predicted_proba_positive"].to_numpy()

    section_title("Diagnostic Curves")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(roc_curve_chart(y_true, y_proba, theme_mode), use_container_width=True)
        st.plotly_chart(
            confusion_matrix_chart(y_true, y_pred, theme_mode), use_container_width=True
        )
    with col2:
        st.plotly_chart(pr_curve_chart(y_true, y_proba, theme_mode), use_container_width=True)
        st.plotly_chart(
            calibration_curve_chart(y_true, y_proba, theme_mode), use_container_width=True
        )

    section_title("Cross-Validation Statistics")
    model_training_config = utils.get_model_training_config()
    cv_results = utils.load_json_report(
        str(model_training_config.resolve(model_training_config.reports.cv_results_path))
    )
    roc_auc_cv = cv_results["roc_auc"]
    kpi_row(
        [
            ("CV ROC-AUC (mean)", f"{roc_auc_cv['mean']:.3f}", f"n={roc_auc_cv['n_folds']} folds"),
            ("Std. deviation", f"{roc_auc_cv['std']:.3f}", None),
            (
                "95% CI",
                f"[{roc_auc_cv['ci_95_lower']:.3f}, {roc_auc_cv['ci_95_upper']:.3f}]",
                None,
            ),
        ]
    )
    st.plotly_chart(
        cv_score_distribution_chart(roc_auc_cv["values"], theme_mode), use_container_width=True
    )

    section_title("Learning Curve")
    _embed_saved_figure(
        model_training_config.resolve(model_training_config.reports.figures_dir)
        / "learning_curve.html"
    )


def _embed_saved_figure(path: Path) -> None:
    if not path.is_file():
        st.caption(f"Figure not found: {path.name}")
        return
    html = path.read_text(encoding="utf-8")
    components.html(html, height=460, scrolling=True)
