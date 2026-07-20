"""Publication-quality EDA figures, saved to ``reports/figures/``.

Uses the non-interactive ``Agg`` matplotlib backend since this runs as part
of a batch pipeline, not an interactive session.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from loan_ai.utils.config import AppConfig  # noqa: E402
from loan_ai.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)

sns.set_theme(style="whitegrid", palette="deep")
_DPI = 150


def _savefig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path)


def plot_class_distribution(df: pd.DataFrame, target_column: str, output_dir: Path) -> Path:
    """Bar chart of target class counts."""
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[target_column].astype(str).str.strip().value_counts()
    sns.barplot(x=counts.index, y=counts.values, ax=ax)
    ax.set_title("Target Class Distribution")
    ax.set_xlabel(target_column)
    ax.set_ylabel("Count")
    for i, value in enumerate(counts.values):
        ax.text(i, value, f"{value}", ha="center", va="bottom")
    path = output_dir / "class_distribution.png"
    _savefig(fig, path)
    return path


def plot_missing_values_heatmap(df: pd.DataFrame, output_dir: Path) -> Path:
    """Heatmap showing the location of missing values across the dataset."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.isna(), cbar=False, yticklabels=False, cmap="viridis", ax=ax)
    ax.set_title("Missing Values Heatmap")
    path = output_dir / "missing_values_heatmap.png"
    _savefig(fig, path)
    return path


def plot_histograms(df: pd.DataFrame, numerical_columns: list[str], output_dir: Path) -> Path:
    """Grid of histograms, one per numerical column."""
    columns = [c for c in numerical_columns if c in df.columns]
    n_cols = 3
    n_rows = -(-len(columns) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows))
    axes = axes.flatten()
    for ax, col in zip(axes, columns, strict=False):
        sns.histplot(df[col].dropna(), kde=True, ax=ax)
        ax.set_title(col)
    for ax in axes[len(columns):]:
        ax.axis("off")
    fig.suptitle("Numerical Feature Distributions", y=1.02)
    path = output_dir / "histograms.png"
    _savefig(fig, path)
    return path


def plot_boxplots(df: pd.DataFrame, numerical_columns: list[str], output_dir: Path) -> Path:
    """Grid of boxplots, one per numerical column, for outlier inspection."""
    columns = [c for c in numerical_columns if c in df.columns]
    n_cols = 3
    n_rows = -(-len(columns) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows))
    axes = axes.flatten()
    for ax, col in zip(axes, columns, strict=False):
        sns.boxplot(y=df[col].dropna(), ax=ax)
        ax.set_title(col)
    for ax in axes[len(columns):]:
        ax.axis("off")
    fig.suptitle("Numerical Feature Boxplots", y=1.02)
    path = output_dir / "boxplots.png"
    _savefig(fig, path)
    return path


def plot_correlation_heatmap(
    df: pd.DataFrame, numerical_columns: list[str], output_dir: Path
) -> Path:
    """Heatmap of the Pearson correlation matrix among numerical columns."""
    columns = [c for c in numerical_columns if c in df.columns]
    corr = df[columns].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("Correlation Heatmap")
    path = output_dir / "correlation_heatmap.png"
    _savefig(fig, path)
    return path


def plot_pairwise_correlation(
    df: pd.DataFrame, numerical_columns: list[str], target_column: str, output_dir: Path
) -> Path:
    """Pairwise scatter matrix of numerical columns, colored by target class."""
    columns = [c for c in numerical_columns if c in df.columns]
    plot_df = df[[*columns, target_column]].copy()
    plot_df[target_column] = plot_df[target_column].astype(str).str.strip()
    grid = sns.pairplot(
        plot_df,
        hue=target_column,
        corner=True,
        diag_kind="kde",
        plot_kws={"alpha": 0.5, "s": 12},
    )
    grid.fig.suptitle("Pairwise Correlation Matrix", y=1.02)
    path = output_dir / "pairwise_correlation_matrix.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.fig.savefig(path, dpi=_DPI, bbox_inches="tight")
    plt.close(grid.fig)
    logger.info("Saved figure: %s", path)
    return path


def generate_all_figures(df: pd.DataFrame, config: AppConfig) -> list[Path]:
    """Generate and save every EDA figure required for Module 1.

    Args:
        df: The cleaned dataset.
        config: The validated application configuration.

    Returns:
        List of paths to the saved figure files.
    """
    output_dir = config.resolve(config.reports.figures_dir)
    logger.info("Generating EDA figures into %s", output_dir)

    paths = [
        plot_class_distribution(df, config.data.target_column, output_dir),
        plot_missing_values_heatmap(df, output_dir),
        plot_histograms(df, config.columns.numerical, output_dir),
        plot_boxplots(df, config.columns.numerical, output_dir),
        plot_correlation_heatmap(df, config.columns.numerical, output_dir),
        plot_pairwise_correlation(
            df, config.columns.numerical, config.data.target_column, output_dir
        ),
    ]
    logger.info("Generated %d EDA figures.", len(paths))
    return paths
