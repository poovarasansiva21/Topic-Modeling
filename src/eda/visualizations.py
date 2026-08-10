"""EDA plotting utilities for the processed topic-modeling dataset."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _prepare_plot_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )


def _save_bar_plot(data: pd.DataFrame, x: str, y: str, title: str, xlabel: str, ylabel: str, output_path: Path) -> Path:
    _prepare_plot_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=data, x=x, y=y, ax=ax, color="#2B6CB0")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _save_histogram(data: pd.Series, title: str, xlabel: str, ylabel: str, output_path: Path) -> Path:
    _prepare_plot_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data.dropna(), bins=10, ax=ax, color="#2F855A")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def create_eda_figures(tables: dict[str, pd.DataFrame], output_dir: str | Path) -> dict[str, Path]:
    """Create and save the required EDA figures."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    saved_paths: dict[str, Path] = {}

    source_table = tables.get("documents_by_source", pd.DataFrame(columns=["source", "documents"]))
    if not source_table.empty:
        saved_paths["source_distribution"] = _save_bar_plot(
            source_table,
            x="source",
            y="documents",
            title="Documents by Source",
            xlabel="Source",
            ylabel="Documents",
            output_path=output_path / "source_distribution.png",
        )

    year_table = tables.get("documents_by_year", pd.DataFrame(columns=["year", "documents"]))
    if not year_table.empty:
        saved_paths["year_distribution"] = _save_bar_plot(
            year_table,
            x="year",
            y="documents",
            title="Documents by Year",
            xlabel="Year",
            ylabel="Documents",
            output_path=output_path / "year_distribution.png",
        )

    text_length_table = tables.get("text_lengths", pd.DataFrame(columns=["text_length"]))
    if not text_length_table.empty and "text_length" in text_length_table.columns:
        saved_paths["text_length_distribution"] = _save_histogram(
            text_length_table["text_length"],
            title="Text Length Distribution",
            xlabel="Characters",
            ylabel="Documents",
            output_path=output_path / "text_length_distribution.png",
        )

    top_unigrams = tables.get("top_unigrams", pd.DataFrame(columns=["term", "frequency"]))
    if not top_unigrams.empty:
        saved_paths["top_unigrams"] = _save_bar_plot(
            top_unigrams.head(15).iloc[::-1],
            x="term",
            y="frequency",
            title="Top Unigrams",
            xlabel="Term",
            ylabel="Frequency",
            output_path=output_path / "top_unigrams.png",
        )

    top_bigrams = tables.get("top_bigrams", pd.DataFrame(columns=["term", "frequency"]))
    if not top_bigrams.empty:
        saved_paths["top_bigrams"] = _save_bar_plot(
            top_bigrams.head(15).iloc[::-1],
            x="term",
            y="frequency",
            title="Top Bigrams",
            xlabel="Term",
            ylabel="Frequency",
            output_path=output_path / "top_bigrams.png",
        )

    top_trigrams = tables.get("top_trigrams", pd.DataFrame(columns=["term", "frequency"]))
    if not top_trigrams.empty:
        saved_paths["top_trigrams"] = _save_bar_plot(
            top_trigrams.head(15).iloc[::-1],
            x="term",
            y="frequency",
            title="Top Trigrams",
            xlabel="Term",
            ylabel="Frequency",
            output_path=output_path / "top_trigrams.png",
        )

    return saved_paths
