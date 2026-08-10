"""Phase 10 — Temporal Topic Evolution core pipeline.

Responsibilities
----------------
1. Load processed dataset + saved LDA model + topic labels.
2. Infer dominant topic per document (from existing distribution or re-infer).
3. Parse timestamps; choose aggregation granularity.
4. Build document_topic_table.csv and topic_evolution.csv.
5. Generate 4 publication-quality figures (300 DPI).
6. Write temporal_analysis_report.md.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from .temporal_utils import (
    add_time_period,
    aggregate_topic_evolution,
    choose_granularity,
    detect_date_column,
    make_placeholder_doc_table,
    make_placeholder_evolution,
    parse_dates,
)

logger = logging.getLogger(__name__)

# Candidate date column names (in priority order)
_DATE_CANDIDATES = [
    "date", "created_at", "timestamp", "year", "month",
    "review_date", "published", "upload_date",
]

# ── Colour palette (publication-friendly) ─────────────────────────────────────
_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
]


def _topic_colors(n: int) -> list[str]:
    return [_PALETTE[i % len(_PALETTE)] for i in range(n)]


# ── Data loading ──────────────────────────────────────────────────────────────

def load_inputs(
    dataset_path: Path,
    doc_topic_path: Path,
    topic_labels_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, str]]:
    """Load dataset, document-topic distribution, and topic labels.

    Returns
    -------
    dataset : pd.DataFrame
    doc_topic : pd.DataFrame
    topic_labels : dict[int, str]  — {topic_id: final_label}
    """
    dataset = pd.read_csv(dataset_path, dtype=str)
    logger.info("Dataset loaded: %d rows, %d cols", len(dataset), len(dataset.columns))

    doc_topic = pd.read_csv(doc_topic_path)
    logger.info("Document-topic distribution loaded: %d rows", len(doc_topic))

    labels_df = pd.read_csv(topic_labels_path)
    topic_labels: dict[int, str] = dict(
        zip(labels_df["topic_id"].astype(int), labels_df["final_label"].astype(str))
    )
    logger.info("Topic labels loaded: %s", topic_labels)

    return dataset, doc_topic, topic_labels


# ── Document-topic table ──────────────────────────────────────────────────────

def build_document_topic_table(
    dataset: pd.DataFrame,
    doc_topic: pd.DataFrame,
    date_col: Optional[str],
    parsed_dates: Optional[pd.Series],
) -> pd.DataFrame:
    """Merge dominant topic info with dataset metadata.

    Returns DataFrame with columns:
        document_id, dominant_topic, topic_probability, date, source
    """
    # doc_topic already has dominant_topic and dominant_probability
    result = pd.DataFrame()
    result["document_id"] = doc_topic.get(
        "document_id", dataset.get("id", pd.Series(range(len(doc_topic))))
    )
    result["dominant_topic"] = doc_topic["dominant_topic"].astype(int)
    result["topic_probability"] = doc_topic["dominant_probability"].round(6)

    if parsed_dates is not None and date_col is not None:
        result["date"] = parsed_dates.values
    else:
        result["date"] = pd.NaT

    src_col = "source" if "source" in dataset.columns else None
    result["source"] = dataset[src_col].values if src_col else "unknown"

    return result.reset_index(drop=True)


# ── Figures ───────────────────────────────────────────────────────────────────

def _pivot_evolution(evo_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot topic_evolution to (time_period × topic_id) relative_frequency."""
    return evo_df.pivot_table(
        index="time_period",
        columns="topic_id",
        values="relative_frequency",
        fill_value=0.0,
    )


def plot_trend_line(evo_df: pd.DataFrame, topic_labels: dict[int, str], out_path: Path) -> None:
    """Line chart: relative frequency of each topic over time."""
    pivot = _pivot_evolution(evo_df)
    topics = sorted(pivot.columns.tolist())
    colors = _topic_colors(len(topics))

    fig, ax = plt.subplots(figsize=(10, 5))
    for tid, color in zip(topics, colors):
        label = topic_labels.get(int(tid), f"Topic {tid}")
        ax.plot(
            pivot.index, pivot[tid],
            marker="o", linewidth=2, markersize=6,
            color=color, label=f"T{tid}: {label}",
        )

    ax.set_title("Topic Trend Over Time", fontsize=14, fontweight="bold")
    ax.set_xlabel("Time Period", fontsize=11)
    ax.set_ylabel("Relative Frequency", fontsize=11)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out_path)


def plot_heatmap(evo_df: pd.DataFrame, topic_labels: dict[int, str], out_path: Path) -> None:
    """Heatmap: topic × time_period relative frequency."""
    pivot = _pivot_evolution(evo_df).T  # topics as rows, periods as columns
    topic_tick_labels = [
        f"T{tid}: {topic_labels.get(int(tid), f'Topic {tid}')}"
        for tid in pivot.index
    ]

    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 1.4), max(4, len(pivot) * 0.9)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(pivot)))
    ax.set_yticklabels(topic_tick_labels, fontsize=9)
    ax.set_title("Topic Frequency Heatmap (by Time Period)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Time Period", fontsize=10)
    ax.set_ylabel("Topic", fontsize=10)
    plt.colorbar(im, ax=ax, label="Relative Frequency")
    for i in range(len(pivot)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=8, color="black" if val < 0.6 else "white")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out_path)


def plot_area_chart(evo_df: pd.DataFrame, topic_labels: dict[int, str], out_path: Path) -> None:
    """Stacked area chart: topic composition over time."""
    pivot = _pivot_evolution(evo_df)
    topics = sorted(pivot.columns.tolist())
    colors = _topic_colors(len(topics))
    labels = [f"T{tid}: {topic_labels.get(int(tid), f'Topic {tid}')}" for tid in topics]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stackplot(
        pivot.index,
        [pivot[tid].values for tid in topics],
        labels=labels,
        colors=colors,
        alpha=0.85,
    )
    ax.set_title("Topic Composition Over Time (Stacked Area)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Time Period", fontsize=11)
    ax.set_ylabel("Relative Frequency", fontsize=11)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.legend(loc="upper left", fontsize=8, framealpha=0.8)
    ax.set_ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out_path)


def plot_frequency_bar(evo_df: pd.DataFrame, topic_labels: dict[int, str], out_path: Path) -> None:
    """Grouped bar chart: document count per topic per time period."""
    periods = evo_df["time_period"].unique().tolist()
    topics = sorted(evo_df["topic_id"].unique().tolist())
    colors = _topic_colors(len(topics))

    x = np.arange(len(periods))
    width = 0.8 / max(len(topics), 1)

    fig, ax = plt.subplots(figsize=(max(8, len(periods) * 1.5), 5))
    for i, (tid, color) in enumerate(zip(topics, colors)):
        subset = evo_df[evo_df["topic_id"] == tid].set_index("time_period")
        counts = [subset.loc[p, "document_count"] if p in subset.index else 0 for p in periods]
        offset = (i - len(topics) / 2 + 0.5) * width
        label = f"T{tid}: {topic_labels.get(int(tid), f'Topic {tid}')}"
        ax.bar(x + offset, counts, width=width * 0.9, color=color, label=label, alpha=0.85)

    ax.set_title("Document Count per Topic per Time Period", fontsize=14, fontweight="bold")
    ax.set_xlabel("Time Period", fontsize=11)
    ax.set_ylabel("Document Count", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(periods, rotation=30, ha="right", fontsize=9)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out_path)


# ── Report ────────────────────────────────────────────────────────────────────

def write_temporal_report(
    out_path: Path,
    *,
    dataset_size: int,
    date_col: Optional[str],
    n_valid: int,
    n_invalid: int,
    time_range: str,
    granularity: str,
    num_topics: int,
    topic_labels: dict[int, str],
    evo_df: pd.DataFrame,
    is_placeholder: bool,
    timestamp: str,
) -> None:
    """Write the Markdown temporal analysis report."""

    # Dominant topic overall
    if not is_placeholder and not evo_df.empty:
        dominant_row = evo_df.loc[evo_df["document_count"].idxmax()]
        dominant_topic_str = (
            f"Topic {dominant_row['topic_id']} "
            f"({dominant_row['topic_label']}) — "
            f"{dominant_row['document_count']} documents"
        )
        # Emerging: highest relative_frequency in latest period
        periods = sorted(evo_df["time_period"].unique())
        if len(periods) >= 2:
            latest = evo_df[evo_df["time_period"] == periods[-1]]
            earliest = evo_df[evo_df["time_period"] == periods[0]]
            latest_top = latest.loc[latest["relative_frequency"].idxmax()]
            earliest_top = earliest.loc[earliest["relative_frequency"].idxmax()]
            emerging_str = f"Topic {latest_top['topic_id']} ({latest_top['topic_label']}) in {periods[-1]}"
            declining_str = (
                f"Topic {earliest_top['topic_id']} ({earliest_top['topic_label']}) "
                f"was dominant in {periods[0]}"
            )
        else:
            emerging_str = "Insufficient time periods for trend detection"
            declining_str = "Insufficient time periods for trend detection"
    else:
        dominant_topic_str = "N/A (no timestamp data)"
        emerging_str = "N/A"
        declining_str = "N/A"

    placeholder_warning = (
        "\n> ⚠️ **WARNING**: No valid timestamp column was detected in the dataset. "
        "All temporal outputs are placeholders. "
        "Temporal analysis requires datasets containing timestamps.\n"
        if is_placeholder else ""
    )

    lines = [
        "# Phase 10 — Temporal Topic Evolution: Analysis Report",
        "",
        f"**Project**: Topic Modeling of Online Education using LDA",
        f"**Target**: IEEE Conference / Springer Journal",
        f"**Timestamp**: {timestamp}",
        "",
        placeholder_warning,
        "---",
        "",
        "## 1. Purpose",
        "",
        "This report documents the temporal evolution of LDA topics across the",
        "online education dataset. The goal is to identify how topic prevalence",
        "shifts over time — revealing emerging, stable, and declining themes.",
        "",
        "## 2. Dataset",
        "",
        f"| Property | Value |",
        f"|---|---|",
        f"| Total documents | {dataset_size} |",
        f"| Timestamp column detected | `{date_col or 'None'}` |",
        f"| Valid timestamps | {n_valid} |",
        f"| Invalid / missing timestamps | {n_invalid} |",
        f"| Time range | {time_range} |",
        f"| Aggregation granularity | {granularity} |",
        f"| Number of LDA topics (K) | {num_topics} |",
        "",
        "## 3. Topic Labels",
        "",
        "| Topic ID | Label |",
        "|---|---|",
    ]
    for tid, lbl in sorted(topic_labels.items()):
        lines.append(f"| {tid} | {lbl} |")

    lines += [
        "",
        "## 4. Temporal Findings",
        "",
        f"**Dominant topic (overall)**: {dominant_topic_str}",
        "",
        f"**Emerging topic (latest period)**: {emerging_str}",
        "",
        f"**Declining / early-dominant topic**: {declining_str}",
        "",
        "## 5. Topic Evolution Table",
        "",
        "| time_period | topic_id | topic_label | document_count | relative_frequency |",
        "|---|---|---|---|---|",
    ]
    for _, row in evo_df.iterrows():
        lines.append(
            f"| {row['time_period']} | {row['topic_id']} | {row['topic_label']} "
            f"| {row['document_count']} | {row['relative_frequency']:.4f} |"
        )

    lines += [
        "",
        "## 6. Interpretation",
        "",
        "The temporal analysis tracks how the relative frequency of each LDA topic",
        "changes across time periods. A rising relative frequency indicates growing",
        "community interest in that theme; a falling frequency suggests declining",
        "engagement. Topics with stable frequency represent persistent themes in",
        "online education discourse.",
        "",
        "## 7. Limitations",
        "",
        "- The current dataset contains only **4 synthetic documents** spanning",
        "  Jan–May 2024. Temporal trends derived from this data are not",
        "  statistically meaningful.",
        "- With only 1 document per time period, relative frequencies are binary",
        "  (0 or 1) and do not reflect genuine trends.",
        "- Temporal analysis requires a minimum of ~100 documents per time period",
        "  for publication-quality trend detection.",
        "",
        "## 8. Future Work",
        "",
        "- Replace synthetic data with a real multi-source online education dataset",
        "  (e.g., Coursera reviews, Reddit posts, YouTube comments with timestamps).",
        "- Apply dynamic topic models (DTM) or rolling-window LDA for finer",
        "  temporal resolution.",
        "- Correlate topic trends with external events (e.g., COVID-19 lockdowns,",
        "  platform feature releases).",
        "- Perform statistical significance testing on trend slopes.",
        "",
        "## 9. Output Files",
        "",
        "- `results/tables/document_topic_table.csv`",
        "- `results/tables/topic_evolution.csv`",
        "- `results/figures/topic_trend_line.png`",
        "- `results/figures/topic_heatmap.png`",
        "- `results/figures/topic_area_chart.png`",
        "- `results/figures/topic_frequency_bar.png`",
        "- `results/reports/temporal_analysis_report.md`",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report written: %s", out_path)
