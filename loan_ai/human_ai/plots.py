"""Step 6: publication-quality Plotly figures for Module 5.

Pure plotting layer, mirroring ``uncertainty/plots.py``: every function
takes plain arrays/DataFrames computed elsewhere (``router.py``,
``simulation.py``, ``evaluation.py``) and never recomputes a routing
decision itself, except :func:`plot_expected_cost_curve`, which explicitly
sweeps one cost parameter to trace out a curve (its entire purpose).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from loan_ai.human_ai.cost_model import (
    compute_expected_costs,
    compute_realized_cost,
    select_min_cost_action,
)
from loan_ai.human_ai.decision_policy import (
    AUTOMATIC_APPROVAL,
    AUTOMATIC_REJECTION,
    DECISION_STATE_LABELS,
    HUMAN_REVIEW,
    SENIOR_EXPERT_REVIEW,
)
from loan_ai.uncertainty.risk_analysis import compute_risk_coverage_curve
from loan_ai.utils.config import CostModelConfig
from loan_ai.utils.logging import get_logger
from loan_ai.utils.plotting import PLOTLY_TEMPLATE, save_figure

logger = get_logger(__name__)

_STATE_COLORS = {
    AUTOMATIC_APPROVAL: "#2ca02c",
    AUTOMATIC_REJECTION: "#1f77b4",
    HUMAN_REVIEW: "#ff7f0e",
    SENIOR_EXPERT_REVIEW: "#d62728",
}


def plot_decision_distribution(decision_state: np.ndarray, output_dir: Path) -> Path:
    """Bar chart of the four decision states for the proposed (adaptive) policy."""
    counts = pd.Series(decision_state).value_counts().reindex(DECISION_STATE_LABELS, fill_value=0)
    fig = go.Figure(
        go.Bar(
            x=counts.index,
            y=counts.values,
            marker_color=[_STATE_COLORS[label] for label in counts.index],
        )
    )
    fig.update_layout(
        title="Decision Distribution (Adaptive Routing)",
        xaxis_title="Decision state",
        yaxis_title="Count",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "decision_distribution")


def plot_decision_flow_sankey(
    y_pred: np.ndarray, decision_state: np.ndarray, output_dir: Path
) -> Path:
    """Sankey diagram: model's raw prediction -> final routed decision.

    Makes visible how much of each predicted class gets escalated away
    from an automatic decision by the cost model / business rules.
    """
    y_pred = np.asarray(y_pred)
    decision_state = np.asarray(decision_state, dtype=object)

    source_labels = ["Model: Approve", "Model: Reject"]
    all_labels = source_labels + DECISION_STATE_LABELS
    label_index = {label: i for i, label in enumerate(all_labels)}

    sources, targets, values = [], [], []
    for pred_value, pred_label in ((0, "Model: Approve"), (1, "Model: Reject")):
        mask = y_pred == pred_value
        for state in DECISION_STATE_LABELS:
            count = int((decision_state[mask] == state).sum())
            if count == 0:
                continue
            sources.append(label_index[pred_label])
            targets.append(label_index[state])
            values.append(count)

    node_colors = ["#7f7f7f", "#7f7f7f"] + [_STATE_COLORS[label] for label in DECISION_STATE_LABELS]
    fig = go.Figure(
        go.Sankey(
            node={"label": all_labels, "color": node_colors, "pad": 20, "thickness": 18},
            link={"source": sources, "target": targets, "value": values},
        )
    )
    fig.update_layout(
        title="Decision Flow: Model Prediction to Final Routed Decision", template=PLOTLY_TEMPLATE
    )
    return save_figure(fig, output_dir, "decision_flow_sankey")


def plot_coverage_vs_accuracy_by_policy(evaluation_df: pd.DataFrame, output_dir: Path) -> Path:
    """Coverage vs. selective accuracy, one point per policy.

    The ideal region is top-right: high coverage (little human workload)
    without sacrificing accuracy on the automatically-decided samples.
    """
    fig = go.Figure(
        go.Scatter(
            x=evaluation_df["coverage"],
            y=evaluation_df["selective_accuracy"],
            mode="markers+text",
            text=evaluation_df["policy"],
            textposition="top center",
            marker={"size": 14, "color": "#1f77b4"},
        )
    )
    fig.update_layout(
        title="Coverage vs. Selective Accuracy by Policy",
        xaxis_title="Coverage (automation rate)",
        yaxis_title="Selective accuracy (on automatic decisions only)",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "coverage_vs_accuracy_by_policy")


def plot_human_workload_by_policy(evaluation_df: pd.DataFrame, output_dir: Path) -> Path:
    """Bar chart of human intervention rate (Human + Senior Review) per policy."""
    fig = go.Figure(
        go.Bar(
            x=evaluation_df["policy"],
            y=evaluation_df["human_intervention_rate"],
            marker_color="#ff7f0e",
        )
    )
    fig.update_layout(
        title="Human Workload by Policy",
        xaxis_title="Policy",
        yaxis_title="Human intervention rate",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "human_workload_by_policy")


def plot_expected_cost_curve(
    p_reject: np.ndarray,
    y_true: np.ndarray,
    cost_config: CostModelConfig,
    output_dir: Path,
    n_points: int = 25,
) -> Path:
    """Sweep the human-review cost parameter and trace resulting total cost + automation rate.

    Shows the tradeoff this module's cost model makes explicit: a cheaper
    human review draws more cases away from automatic decisions (lower
    automation rate) but changes total realized cost — the actual shape of
    that curve (and whether it has an interior minimum) is what justifies
    the configured ``cost_human_review`` value rather than an arbitrary one.
    """
    p_reject = np.asarray(p_reject, dtype=float)
    y_true = np.asarray(y_true)

    max_sweep = max(cost_config.cost_false_approval, cost_config.cost_false_rejection)
    sweep = np.linspace(0.01, max_sweep, n_points)

    total_costs, automation_rates = [], []
    for human_cost in sweep:
        swept_config = cost_config.model_copy(
            update={
                "cost_human_review": float(human_cost),
                "cost_senior_review": float(human_cost) * 2,
            }
        )
        expected_costs = compute_expected_costs(p_reject, swept_config)
        action, _ = select_min_cost_action(expected_costs)
        realized = compute_realized_cost(action, y_true, swept_config)
        total_costs.append(float(realized.sum()))
        automation_rates.append(float(np.isin(action, ["approve", "reject"]).mean()))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sweep, y=total_costs, mode="lines", name="Total realized cost"))
    fig.add_trace(
        go.Scatter(
            x=sweep,
            y=np.array(automation_rates) * max(total_costs),
            mode="lines",
            name="Automation rate (rescaled)",
            line={"dash": "dash", "color": "gray"},
        )
    )
    fig.update_layout(
        title="Expected Cost Curve (sweeping human-review cost)",
        xaxis_title="cost_human_review (senior scaled at 2x)",
        yaxis_title="Total realized cost / rescaled automation rate",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "expected_cost_curve")


def plot_routing_distribution_by_policy(
    policy_decisions: dict[str, np.ndarray], output_dir: Path
) -> Path:
    """Stacked bar of the four decision states, one bar per policy."""
    fig = go.Figure()
    for state in DECISION_STATE_LABELS:
        counts = [int((decisions == state).sum()) for decisions in policy_decisions.values()]
        fig.add_trace(
            go.Bar(
                x=list(policy_decisions.keys()),
                y=counts,
                name=state,
                marker_color=_STATE_COLORS[state],
            )
        )
    fig.update_layout(
        title="Routing Distribution by Policy",
        xaxis_title="Policy",
        yaxis_title="Count",
        barmode="stack",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "routing_distribution_by_policy")


def plot_automation_rate_by_policy(evaluation_df: pd.DataFrame, output_dir: Path) -> Path:
    """Bar chart of automation rate per policy."""
    fig = go.Figure(
        go.Bar(
            x=evaluation_df["policy"], y=evaluation_df["automation_rate"], marker_color="#2ca02c"
        )
    )
    fig.update_layout(
        title="Automation Rate by Policy",
        xaxis_title="Policy",
        yaxis_title="Automation rate",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "automation_rate_by_policy")


def plot_risk_vs_coverage(confidence: np.ndarray, correct: np.ndarray, output_dir: Path) -> Path:
    """The Module 4 risk-coverage diagnostic, verified against this module's inputs."""
    curve = (
        compute_risk_coverage_curve(confidence, correct)
        .dropna(subset=["risk"])
        .sort_values("coverage")
    )
    fig = go.Figure(
        go.Scatter(x=curve["coverage"], y=curve["risk"], mode="lines", line={"color": "#d62728"})
    )
    fig.update_layout(
        title="Risk vs. Coverage (confidence-ranked)",
        xaxis_title="Coverage",
        yaxis_title="Risk (error rate among retained)",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "risk_vs_coverage")


def plot_confidence_distribution_by_decision(
    confidence: np.ndarray, decision_state: np.ndarray, output_dir: Path
) -> Path:
    """Confidence distribution split by final decision state.

    Sanity check for the whole module: Automatic states should show
    visibly higher confidence than Human/Senior Review states.
    """
    confidence = np.asarray(confidence, dtype=float)
    decision_state = np.asarray(decision_state, dtype=object)
    fig = go.Figure()
    for state in DECISION_STATE_LABELS:
        mask = decision_state == state
        if not mask.any():
            continue
        fig.add_trace(
            go.Box(y=confidence[mask], name=state, marker_color=_STATE_COLORS[state])
        )
    fig.update_layout(
        title="Confidence Distribution by Decision State",
        yaxis_title="Confidence score",
        template=PLOTLY_TEMPLATE,
    )
    return save_figure(fig, output_dir, "confidence_distribution_by_decision")


def generate_all_human_ai_figures(
    y_pred: np.ndarray,
    decision_state: np.ndarray,
    confidence: np.ndarray,
    correct: np.ndarray,
    p_reject: np.ndarray,
    y_true: np.ndarray,
    cost_config: CostModelConfig,
    evaluation_df: pd.DataFrame,
    policy_decisions: dict[str, np.ndarray],
    output_dir: Path,
) -> list[Path]:
    """Generate and save all 9 Module 5 figures.

    Returns:
        List of paths to the saved (HTML) figure files.
    """
    paths = [
        plot_decision_distribution(decision_state, output_dir),
        plot_decision_flow_sankey(y_pred, decision_state, output_dir),
        plot_coverage_vs_accuracy_by_policy(evaluation_df, output_dir),
        plot_human_workload_by_policy(evaluation_df, output_dir),
        plot_expected_cost_curve(p_reject, y_true, cost_config, output_dir),
        plot_routing_distribution_by_policy(policy_decisions, output_dir),
        plot_automation_rate_by_policy(evaluation_df, output_dir),
        plot_risk_vs_coverage(confidence, correct, output_dir),
        plot_confidence_distribution_by_decision(confidence, decision_state, output_dir),
    ]
    logger.info("Generated %d Module 5 human-AI collaboration figures.", len(paths))
    return paths
