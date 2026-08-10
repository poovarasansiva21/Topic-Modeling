"""Phase 12 — Multi-Source Topic Comparison: figures and report.

Figures
-------
source_topic_distribution.png  — grouped bar: topic % per source
source_topic_heatmap.png        — heatmap: source × topic frequency
source_similarity_heatmap.png   — pairwise cosine similarity matrix
source_sentiment_bar.png        — stacked bar: sentiment per source
source_topic_network.png        — bipartite network: source ↔ topic
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Colour palettes ───────────────────────────────────────────────────────────
_TOPIC_PALETTE  = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                   "#8c564b", "#e377c2", "#7f7f7f"]
_SOURCE_PALETTE = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12", "#9b59b6"]
_SENT_COLORS    = {"positive": "#2ecc71", "neutral": "#3498db", "negative": "#e74c3c"}


def _topic_color(i: int) -> str:
    return _TOPIC_PALETTE[i % len(_TOPIC_PALETTE)]


def _source_color(i: int) -> str:
    return _SOURCE_PALETTE[i % len(_SOURCE_PALETTE)]


def _short(label: str, n: int = 16) -> str:
    return label if len(label) <= n else label[:n - 1] + "…"


# ── Figure 1: Grouped bar — topic distribution per source ─────────────────────

def plot_source_topic_distribution(
    dist_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Grouped bar chart: percentage of each topic per source."""
    sources = sorted(dist_df["source"].unique().tolist())
    topics  = sorted(dist_df["topic_id"].unique().tolist())
    x       = np.arange(len(sources))
    width   = 0.8 / max(len(topics), 1)

    fig, ax = plt.subplots(figsize=(max(8, len(sources) * 2.5), 5))
    for i, tid in enumerate(topics):
        sub  = dist_df[dist_df["topic_id"] == tid].set_index("source")
        vals = [float(sub.loc[s, "percentage"]) if s in sub.index else 0.0
                for s in sources]
        lbl  = dist_df[dist_df["topic_id"] == tid]["topic_label"].iloc[0]
        offset = (i - len(topics) / 2 + 0.5) * width
        ax.bar(x + offset, vals, width * 0.9,
               label=f"T{tid}: {_short(lbl)}", color=_topic_color(i), alpha=0.87)

    ax.set_xticks(x)
    ax.set_xticklabels(sources, fontsize=11)
    ax.set_ylabel("Percentage of Source Documents (%)", fontsize=10)
    ax.set_title("Topic Distribution by Source Platform", fontsize=13, fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out_path)


# ── Figure 2: Heatmap — source × topic frequency ─────────────────────────────

def plot_source_topic_heatmap(
    dist_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Heatmap: relative frequency of each topic per source."""
    pivot = dist_df.pivot_table(
        index="source", columns="topic_id",
        values="percentage", fill_value=0.0,
    )
    topic_labels_row = {
        int(tid): dist_df[dist_df["topic_id"] == tid]["topic_label"].iloc[0]
        for tid in pivot.columns
    }
    col_labels = [f"T{t}: {_short(topic_labels_row[t])}" for t in pivot.columns]

    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 1.6),
                                    max(3, len(pivot) * 1.0)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd", vmin=0)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(col_labels, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index.tolist(), fontsize=10)
    ax.set_title("Topic Frequency Heatmap by Source", fontsize=13, fontweight="bold")
    ax.set_xlabel("Topic", fontsize=10)
    ax.set_ylabel("Source", fontsize=10)
    plt.colorbar(im, ax=ax, label="% of Source Documents")
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            ax.text(j, i, f"{val:.0f}%", ha="center", va="center",
                    fontsize=9, color="black" if val < 60 else "white")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out_path)


# ── Figure 3: Similarity heatmap ──────────────────────────────────────────────

def plot_similarity_heatmap(
    similarity_df: pd.DataFrame,
    sources: list[str],
    out_path: Path,
) -> None:
    """Pairwise cosine similarity matrix heatmap."""
    n = len(sources)
    matrix = np.eye(n)  # diagonal = 1.0 (self-similarity)

    src_idx = {s: i for i, s in enumerate(sources)}
    for _, row in similarity_df.iterrows():
        i = src_idx.get(row["source_A"])
        j = src_idx.get(row["source_B"])
        if i is not None and j is not None:
            matrix[i, j] = float(row["cosine_similarity"])
            matrix[j, i] = float(row["cosine_similarity"])

    fig, ax = plt.subplots(figsize=(max(5, n * 1.5), max(4, n * 1.2)))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_xticklabels(sources, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(n))
    ax.set_yticklabels(sources, fontsize=10)
    ax.set_title("Pairwise Source Cosine Similarity\n(Topic Distribution Vectors)",
                 fontsize=12, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Cosine Similarity")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center",
                    fontsize=10, color="black" if matrix[i, j] < 0.7 else "white")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out_path)


# ── Figure 4: Stacked sentiment bar per source ────────────────────────────────

def plot_source_sentiment_bar(
    sentiment_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Stacked bar: positive / neutral / negative documents per source."""
    agg = (
        sentiment_df.groupby("source")[["positive", "neutral", "negative"]]
        .sum()
        .reset_index()
    )
    sources = agg["source"].tolist()
    pos = agg["positive"].tolist()
    neu = agg["neutral"].tolist()
    neg = agg["negative"].tolist()
    x   = np.arange(len(sources))

    fig, ax = plt.subplots(figsize=(max(6, len(sources) * 2), 5))
    b1 = ax.bar(x, pos, color=_SENT_COLORS["positive"], label="Positive", alpha=0.88)
    b2 = ax.bar(x, neu, bottom=pos, color=_SENT_COLORS["neutral"],  label="Neutral",  alpha=0.88)
    b3 = ax.bar(x, neg,
                bottom=[p + n for p, n in zip(pos, neu)],
                color=_SENT_COLORS["negative"], label="Negative", alpha=0.88)

    ax.set_xticks(x)
    ax.set_xticklabels(sources, fontsize=11)
    ax.set_ylabel("Document Count", fontsize=10)
    ax.set_title("Sentiment Distribution by Source Platform", fontsize=13, fontweight="bold")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out_path)


# ── Figure 5: Bipartite source-topic network ──────────────────────────────────

def plot_source_topic_network(
    nodes: list[dict],
    edges: list[dict],
    out_path: Path,
) -> None:
    """Bipartite network: source nodes on left, topic nodes on right.
    Edge width proportional to relative frequency.
    """
    source_nodes = [n for n in nodes if n["kind"] == "source"]
    topic_nodes  = [n for n in nodes if n["kind"] == "topic"]

    n_src   = len(source_nodes)
    n_topic = len(topic_nodes)

    # Assign y-positions
    src_pos  = {n["id"]: (0.0, (i + 1) / (n_src + 1))
                for i, n in enumerate(source_nodes)}
    top_pos  = {n["id"]: (1.0, (i + 1) / (n_topic + 1))
                for i, n in enumerate(topic_nodes)}
    all_pos  = {**src_pos, **top_pos}

    fig, ax = plt.subplots(figsize=(10, max(5, max(n_src, n_topic) * 1.1)))

    # Draw edges
    max_weight = max((e["weight"] for e in edges), default=1.0)
    for edge in edges:
        x0, y0 = all_pos[edge["source"]]
        x1, y1 = all_pos[edge["target"]]
        lw = 1.0 + 5.0 * edge["weight"] / max(max_weight, 1e-9)
        ax.plot([x0, x1], [y0, y1], color="#aaaaaa", linewidth=lw,
                alpha=0.6, zorder=1)
        # weight label at midpoint
        ax.text(0.5, (y0 + y1) / 2, f"{edge['weight']:.0%}",
                ha="center", va="center", fontsize=7, color="#555555")

    # Draw source nodes
    for i, n in enumerate(source_nodes):
        x, y = src_pos[n["id"]]
        ax.scatter(x, y, s=600, color=_source_color(i), zorder=3)
        ax.text(x - 0.04, y, n["label"], ha="right", va="center",
                fontsize=10, fontweight="bold")

    # Draw topic nodes
    for i, n in enumerate(topic_nodes):
        x, y = top_pos[n["id"]]
        ax.scatter(x, y, s=500, color=_topic_color(i), marker="s", zorder=3)
        ax.text(x + 0.04, y, n["label"], ha="left", va="center", fontsize=9)

    # Legend
    src_patch   = mpatches.Patch(color=_source_color(0), label="Source platform")
    topic_patch = mpatches.Patch(color=_topic_color(0), label="LDA topic")
    ax.legend(handles=[src_patch, topic_patch], loc="lower center",
              fontsize=9, ncol=2)

    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Source–Topic Bipartite Network\n(edge width = relative frequency)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out_path)


# ── Placeholder figure ────────────────────────────────────────────────────────

def placeholder_figure(title: str, message: str, out_path: Path) -> None:
    """Save an informative placeholder figure when data is insufficient."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.text(0.5, 0.5, message, ha="center", va="center",
            fontsize=12, color="gray", wrap=True, transform=ax.transAxes)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


# ── Report ────────────────────────────────────────────────────────────────────

def write_multi_source_report(
    out_path: Path,
    *,
    sources: list[str],
    num_topics: int,
    topic_labels: dict[int, str],
    dist_df: pd.DataFrame,
    similarity_df: pd.DataFrame,
    profiles: dict,
    single_source: bool,
    timestamp: str,
) -> None:
    """Write the Markdown multi-source analysis report."""

    lines = [
        "# Phase 12 — Multi-Source Topic Comparison: Analysis Report",
        "",
        f"**Project**: A Multi-Source Temporal and Sentiment-Aware LDA Framework "
        f"for Topic Modeling of Online Education",
        f"**Target**: IEEE Conference / Springer Journal",
        f"**Timestamp**: {timestamp}",
        "",
        "---",
        "",
        "## 1. Research Question",
        "",
        "**RQ4**: How do educational discussion topics differ across online learning platforms?",
        "",
        "## 2. Purpose",
        "",
        "This phase compares LDA topic distributions across multiple data sources to identify:",
        "- Platform-specific educational interests",
        "- Common educational challenges shared across platforms",
        "- Shared discussion themes",
        "- Unique platform characteristics",
        "",
        "## 3. Datasets Analysed",
        "",
        f"| Property | Value |",
        f"|---|---|",
        f"| Sources detected | {', '.join(sources)} |",
        f"| Number of sources | {len(sources)} |",
        f"| Number of LDA topics (K) | {num_topics} |",
        f"| Total documents | {int(dist_df['document_count'].sum())} |",
        "",
    ]

    if single_source:
        lines += [
            "> **WARNING**: Only one source was detected in the current dataset.",
            "> Multi-source comparison requires datasets from multiple platforms.",
            "> Pairwise similarity metrics (Jaccard, cosine) cannot be computed.",
            "",
        ]

    lines += [
        "## 4. Topic Distribution by Source",
        "",
        "| source | topic_id | topic_label | document_count | percentage |",
        "|---|---|---|---|---|",
    ]
    for _, row in dist_df.iterrows():
        lines.append(
            f"| {row['source']} | {row['topic_id']} | {row['topic_label']} "
            f"| {row['document_count']} | {row['percentage']:.1f}% |"
        )

    lines += ["", "## 5. Source Profiles", ""]
    for src, prof in profiles.items():
        lines += [
            f"### {src}",
            f"- Documents: {prof['document_count']}",
            f"- Dominant topic: Topic {prof['dominant_topic_id']} "
            f"({prof['dominant_topic_label']})",
            f"- Topics present: {prof['topic_ids']}",
            f"- Average sentiment: {prof['avg_sentiment']:.4f} "
            f"({prof['top_sentiment']})",
            "",
        ]

    if not single_source and not similarity_df.empty:
        lines += [
            "## 6. Pairwise Source Similarity",
            "",
            "| source_A | source_B | jaccard | cosine | shared_topics | unique_topics |",
            "|---|---|---|---|---|---|",
        ]
        for _, row in similarity_df.iterrows():
            lines.append(
                f"| {row['source_A']} | {row['source_B']} "
                f"| {row['jaccard_similarity']:.4f} | {row['cosine_similarity']:.4f} "
                f"| {row['shared_topics']} | {row['unique_topics']} |"
            )
        lines.append("")

    lines += [
        "## 7. Platform Differences",
        "",
        "Topics with high relative frequency in one source but low in another",
        "indicate platform-specific educational interests. Topics present in all",
        "sources represent universal online education themes.",
        "",
        "## 8. Educational Implications",
        "",
        "- **Shared themes** across platforms represent core online education challenges",
        "  that are platform-agnostic — these are high-priority research targets.",
        "- **Platform-unique themes** suggest that different learner communities",
        "  have distinct needs and discussion patterns.",
        "- Sentiment differences across platforms may reflect differences in",
        "  learner demographics, course quality, or community culture.",
        "",
        "## 9. Limitations",
        "",
        "- The current dataset contains only **4 synthetic documents** across 2 sources.",
        "  Statistical comparisons are not meaningful at this scale.",
        "- With only 2 documents per source, topic distributions are binary.",
        "- A minimum of ~50 documents per source is recommended for reliable comparison.",
        "",
        "## 10. Future Work",
        "",
        "- Expand to real multi-source datasets (Coursera, Reddit, YouTube, edX).",
        "- Apply statistical tests (chi-squared, KL divergence) for topic distribution",
        "  differences.",
        "- Perform temporal multi-source comparison to track platform divergence over time.",
        "",
        "## 11. Output Files",
        "",
        "- `results/tables/source_topic_distribution.csv`",
        "- `results/tables/source_topic_sentiment.csv`",
        "- `results/tables/source_similarity.csv`",
        "- `results/figures/source_topic_distribution.png`",
        "- `results/figures/source_topic_heatmap.png`",
        "- `results/figures/source_similarity_heatmap.png`",
        "- `results/figures/source_sentiment_bar.png`",
        "- `results/figures/source_topic_network.png`",
        "- `results/reports/multi_source_analysis_report.md`",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report written: %s", out_path)
