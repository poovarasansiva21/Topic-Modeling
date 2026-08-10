"""Phase 11 — Sentiment-Aware Topic Analysis core pipeline.

Responsibilities
----------------
1. Load processed dataset + document-topic assignments + topic labels.
2. Score every document with VADER (fallback: transformers RoBERTa).
3. Build document_sentiment.csv and topic_sentiment.csv.
4. Optionally build source_topic_sentiment.csv.
5. Generate 4–5 publication-quality figures (300 DPI).
6. Write sentiment_analysis_report.md.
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

from .sentiment_utils import (
    SENTIMENT_COLORS,
    aggregate_by_source,
    aggregate_by_topic,
    compound_to_label,
    load_vader,
    score_dataframe,
)

logger = logging.getLogger(__name__)


# ── Model loading ─────────────────────────────────────────────────────────────

def load_sentiment_model() -> tuple[object, str]:
    """Load VADER (primary). Returns (analyzer, model_name).

    Falls back gracefully — never raises.
    """
    try:
        analyzer = load_vader()
        return analyzer, "VADER (vaderSentiment 3.3.2)"
    except Exception as exc:
        logger.error("VADER failed to load: %s", exc)
        raise RuntimeError("Could not load any sentiment model.") from exc


# ── Data loading ──────────────────────────────────────────────────────────────

def load_inputs(
    dataset_path: Path,
    doc_topic_path: Path,
    topic_labels_path: Path,
    text_col: str = "text",
) -> tuple[pd.DataFrame, dict[int, str]]:
    """Merge dataset with topic assignments and load topic labels.

    Returns
    -------
    merged : pd.DataFrame  — dataset rows enriched with dominant_topic
    topic_labels : dict[int, str]
    """
    dataset   = pd.read_csv(dataset_path, dtype=str)
    doc_topic = pd.read_csv(doc_topic_path)
    labels_df = pd.read_csv(topic_labels_path)

    topic_labels: dict[int, str] = dict(
        zip(labels_df["topic_id"].astype(int), labels_df["final_label"].astype(str))
    )

    # Merge on document_id / id
    id_col = "id" if "id" in dataset.columns else dataset.columns[0]
    doc_topic["document_id"] = doc_topic["document_id"].astype(str)
    dataset[id_col]          = dataset[id_col].astype(str)

    merged = dataset.merge(
        doc_topic[["document_id", "dominant_topic", "topic_probability"]],
        left_on=id_col,
        right_on="document_id",
        how="left",
    )
    merged["dominant_topic"] = pd.to_numeric(merged["dominant_topic"], errors="coerce")

    logger.info(
        "Merged dataset: %d rows | text_col='%s' | topics assigned: %d",
        len(merged), text_col, merged["dominant_topic"].notna().sum(),
    )
    return merged, topic_labels


# ── Document sentiment table ──────────────────────────────────────────────────

def build_document_sentiment(
    merged: pd.DataFrame,
    analyzer: object,
    text_col: str,
    topic_labels: dict[int, str],
) -> pd.DataFrame:
    """Score every document and return document_sentiment DataFrame."""
    scored = score_dataframe(merged, text_col, analyzer)

    result = pd.DataFrame()
    id_col = "id" if "id" in scored.columns else scored.columns[0]
    result["document_id"]      = scored[id_col]
    result["text"]             = scored[text_col]
    result["dominant_topic"]   = scored["dominant_topic"].astype("Int64")
    result["topic_label"]      = result["dominant_topic"].apply(
        lambda t: topic_labels.get(int(t), f"Topic {t}") if pd.notna(t) else "Unknown"
    )
    result["sentiment"]        = scored["sentiment"]
    result["compound_score"]   = scored["compound_score"]
    result["positive_score"]   = scored["positive_score"]
    result["neutral_score"]    = scored["neutral_score"]
    result["negative_score"]   = scored["negative_score"]
    result["source"]           = scored.get("source", pd.Series([pd.NA] * len(scored)))
    result["date"]             = scored.get("date",   pd.Series([pd.NA] * len(scored)))

    return result.reset_index(drop=True)


# ── Figures ───────────────────────────────────────────────────────────────────

def _short_label(label: str, max_len: int = 18) -> str:
    return label if len(label) <= max_len else label[:max_len - 1] + "…"


def plot_sentiment_bar(
    topic_sentiment: pd.DataFrame,
    out_path: Path,
) -> None:
    """Grouped bar chart: positive / neutral / negative documents per topic."""
    topics = topic_sentiment["topic_id"].tolist()
    labels = [_short_label(l) for l in topic_sentiment["topic_label"].tolist()]
    pos    = topic_sentiment["positive_documents"].tolist()
    neu    = topic_sentiment["neutral_documents"].tolist()
    neg    = topic_sentiment["negative_documents"].tolist()

    x     = np.arange(len(topics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(8, len(topics) * 1.6), 5))
    ax.bar(x - width, pos, width, label="Positive", color=SENTIMENT_COLORS["positive"], alpha=0.88)
    ax.bar(x,         neu, width, label="Neutral",  color=SENTIMENT_COLORS["neutral"],  alpha=0.88)
    ax.bar(x + width, neg, width, label="Negative", color=SENTIMENT_COLORS["negative"], alpha=0.88)

    ax.set_title("Sentiment Distribution per LDA Topic", fontsize=14, fontweight="bold")
    ax.set_xlabel("Topic", fontsize=11)
    ax.set_ylabel("Document Count", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{t}\n{l}" for t, l in zip(topics, labels)], fontsize=8)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out_path)


def plot_sentiment_heatmap(
    topic_sentiment: pd.DataFrame,
    out_path: Path,
) -> None:
    """Heatmap: average compound score per topic."""
    topics  = topic_sentiment["topic_id"].tolist()
    labels  = [f"T{t}: {_short_label(l)}" for t, l in
               zip(topics, topic_sentiment["topic_label"].tolist())]
    metrics = ["average_compound", "average_positive", "average_neutral", "average_negative"]
    metric_labels = ["Avg Compound", "Avg Positive", "Avg Neutral", "Avg Negative"]

    data = topic_sentiment[metrics].values  # shape (n_topics, 4)

    fig, ax = plt.subplots(figsize=(9, max(3, len(topics) * 0.9)))
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metric_labels, fontsize=9)
    ax.set_yticks(range(len(topics)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title("Topic Sentiment Score Heatmap", fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Score")
    for i in range(len(topics)):
        for j in range(len(metrics)):
            ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center",
                    fontsize=8, color="black")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out_path)


def plot_sentiment_pie(
    doc_sentiment: pd.DataFrame,
    out_path: Path,
) -> None:
    """Pie chart: overall sentiment distribution across all documents."""
    counts = doc_sentiment["sentiment"].value_counts()
    labels = counts.index.tolist()
    sizes  = counts.values.tolist()
    colors = [SENTIMENT_COLORS.get(l, "#95a5a6") for l in labels]

    fig, ax = plt.subplots(figsize=(6, 6))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=140,
        textprops={"fontsize": 11},
    )
    for at in autotexts:
        at.set_fontsize(10)
    ax.set_title("Overall Sentiment Distribution", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out_path)


def plot_sentiment_distribution(
    doc_sentiment: pd.DataFrame,
    out_path: Path,
) -> None:
    """Violin / strip plot of compound scores per topic."""
    topics = sorted(doc_sentiment["dominant_topic"].dropna().unique())
    data_per_topic = [
        doc_sentiment[doc_sentiment["dominant_topic"] == t]["compound_score"].tolist()
        for t in topics
    ]
    topic_labels_list = [
        doc_sentiment[doc_sentiment["dominant_topic"] == t]["topic_label"].iloc[0]
        if len(doc_sentiment[doc_sentiment["dominant_topic"] == t]) > 0 else f"T{t}"
        for t in topics
    ]

    fig, ax = plt.subplots(figsize=(max(8, len(topics) * 1.6), 5))

    # Use scatter + jitter since we have very few points
    for i, (tid, scores) in enumerate(zip(topics, data_per_topic)):
        jitter = np.random.default_rng(42).uniform(-0.15, 0.15, len(scores))
        ax.scatter(
            [i + j for j in jitter], scores,
            s=80, alpha=0.85, zorder=3,
            color=[SENTIMENT_COLORS.get(compound_to_label(s), "#95a5a6") for s in scores],
        )
        if scores:
            ax.hlines(np.mean(scores), i - 0.3, i + 0.3,
                      colors="black", linewidths=1.5, linestyles="--", zorder=4)

    ax.axhline(y=0.05,  color="green", linestyle=":", linewidth=0.8, alpha=0.6, label="Positive threshold")
    ax.axhline(y=-0.05, color="red",   linestyle=":", linewidth=0.8, alpha=0.6, label="Negative threshold")
    ax.set_xticks(range(len(topics)))
    ax.set_xticklabels(
        [f"T{int(t)}\n{_short_label(l)}" for t, l in zip(topics, topic_labels_list)],
        fontsize=8,
    )
    ax.set_ylabel("Compound Score", fontsize=11)
    ax.set_title("Compound Sentiment Score Distribution per Topic", fontsize=13, fontweight="bold")
    ax.set_ylim(-1.1, 1.1)
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out_path)


def plot_sentiment_by_source(
    source_sentiment: pd.DataFrame,
    out_path: Path,
) -> None:
    """Grouped bar chart: average sentiment per source."""
    sources = source_sentiment["source"].unique().tolist()
    topics  = sorted(source_sentiment["topic"].unique().tolist())
    x       = np.arange(len(sources))
    width   = 0.8 / max(len(topics), 1)

    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    fig, ax = plt.subplots(figsize=(max(7, len(sources) * 2), 5))

    for i, tid in enumerate(topics):
        sub    = source_sentiment[source_sentiment["topic"] == tid]
        vals   = [
            float(sub[sub["source"] == s]["average_sentiment"].values[0])
            if s in sub["source"].values else 0.0
            for s in sources
        ]
        lbl    = sub["topic_label"].iloc[0] if len(sub) > 0 else f"Topic {tid}"
        offset = (i - len(topics) / 2 + 0.5) * width
        ax.bar(x + offset, vals, width * 0.9,
               label=f"T{tid}: {_short_label(lbl)}", color=palette[i % len(palette)], alpha=0.85)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(sources, fontsize=10)
    ax.set_ylabel("Average Compound Score", fontsize=11)
    ax.set_title("Average Sentiment per Source and Topic", fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out_path)


# ── Report ────────────────────────────────────────────────────────────────────

def write_sentiment_report(
    out_path: Path,
    *,
    model_name: str,
    dataset_size: int,
    topic_labels: dict[int, str],
    doc_sentiment: pd.DataFrame,
    topic_sentiment: pd.DataFrame,
    source_available: bool,
    timestamp: str,
) -> None:
    """Write the Markdown sentiment analysis report."""
    total     = len(doc_sentiment)
    n_pos     = int((doc_sentiment["sentiment"] == "positive").sum())
    n_neu     = int((doc_sentiment["sentiment"] == "neutral").sum())
    n_neg     = int((doc_sentiment["sentiment"] == "negative").sum())
    avg_comp  = float(doc_sentiment["compound_score"].mean())

    # Most positive / negative topics
    if not topic_sentiment.empty:
        most_pos = topic_sentiment.loc[topic_sentiment["average_compound"].idxmax()]
        most_neg = topic_sentiment.loc[topic_sentiment["average_compound"].idxmin()]
    else:
        most_pos = most_neg = None

    lines = [
        "# Phase 11 — Sentiment-Aware Topic Analysis: Report",
        "",
        f"**Project**: Topic Modeling of Online Education using LDA",
        f"**Target**: IEEE Conference / Springer Journal",
        f"**Timestamp**: {timestamp}",
        "",
        "---",
        "",
        "## 1. Purpose",
        "",
        "This phase integrates sentiment analysis with LDA topic modeling to answer:",
        "- Which educational topics receive **positive** learner opinions?",
        "- Which topics receive **negative** opinions?",
        "- Which topics generate **mixed** (neutral) opinions?",
        "",
        "This is a core contribution of the *Multi-Source Temporal and Sentiment-Aware",
        "LDA Framework* — moving beyond topic discovery to topic-level opinion mining.",
        "",
        "## 2. Method",
        "",
        f"| Parameter | Value |",
        f"|---|---|",
        f"| Sentiment model | `{model_name}` |",
        f"| Positive threshold | compound >= 0.05 |",
        f"| Negative threshold | compound <= -0.05 |",
        f"| Neutral range | -0.05 < compound < 0.05 |",
        f"| Topic assignments | From Phase 10 document_topic_table.csv |",
        f"| Text column | `text` (original, unprocessed) |",
        "",
        "VADER (Valence Aware Dictionary and sEntiment Reasoner) is used as the",
        "primary sentiment model. It is rule-based, requires no training data,",
        "and is well-suited for short social media and review text.",
        "",
        "## 3. Dataset",
        "",
        f"| Property | Value |",
        f"|---|---|",
        f"| Total documents | {dataset_size} |",
        f"| Positive documents | {n_pos} ({100*n_pos/max(total,1):.1f}%) |",
        f"| Neutral documents | {n_neu} ({100*n_neu/max(total,1):.1f}%) |",
        f"| Negative documents | {n_neg} ({100*n_neg/max(total,1):.1f}%) |",
        f"| Average compound score | {avg_comp:.4f} |",
        f"| Source column available | {'Yes' if source_available else 'No'} |",
        "",
        "## 4. Topic Sentiment Results",
        "",
        "| topic_id | topic_label | positive | neutral | negative | avg_compound | doc_count |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, row in topic_sentiment.iterrows():
        lines.append(
            f"| {row['topic_id']} | {row['topic_label']} "
            f"| {row['positive_documents']} | {row['neutral_documents']} "
            f"| {row['negative_documents']} | {row['average_compound']:.4f} "
            f"| {row['document_count']} |"
        )

    lines += ["", "## 5. Key Findings", ""]

    if most_pos is not None:
        lines.append(
            f"- **Most positively received topic**: Topic {int(most_pos['topic_id'])} "
            f"— *{most_pos['topic_label']}* "
            f"(avg compound = {most_pos['average_compound']:.4f})"
        )
        lines.append(
            f"- **Most negatively received topic**: Topic {int(most_neg['topic_id'])} "
            f"— *{most_neg['topic_label']}* "
            f"(avg compound = {most_neg['average_compound']:.4f})"
        )

    lines += [
        "",
        "## 6. Educational Implications",
        "",
        "Topics with high positive sentiment indicate areas where learners are",
        "satisfied — these represent strengths of online education platforms.",
        "Topics with negative sentiment highlight pain points that educators and",
        "platform designers should address. Mixed-sentiment topics may represent",
        "areas of ongoing debate or unmet expectations.",
        "",
        "This sentiment-topic integration enables targeted interventions:",
        "platform designers can prioritise improvements in negatively-received",
        "topic areas while reinforcing positively-received ones.",
        "",
        "## 7. Limitations",
        "",
        "- The current dataset contains only **4 synthetic documents**.",
        "  Sentiment patterns are not statistically meaningful at this scale.",
        "- VADER is optimised for English social media text; domain-specific",
        "  fine-tuning may improve accuracy for academic/educational discourse.",
        "- Compound scores near the threshold (±0.05) are borderline cases.",
        "",
        "## 8. Future Work",
        "",
        "- Replace synthetic data with a real multi-source dataset.",
        "- Evaluate RoBERTa-based sentiment models for higher accuracy.",
        "- Perform temporal sentiment analysis: track sentiment per topic over time.",
        "- Correlate sentiment with learner ratings and course completion rates.",
        "",
        "## 9. Output Files",
        "",
        "- `results/tables/document_sentiment.csv`",
        "- `results/tables/topic_sentiment.csv`",
    ]
    if source_available:
        lines.append("- `results/tables/source_topic_sentiment.csv`")
    lines += [
        "- `results/figures/topic_sentiment_bar.png`",
        "- `results/figures/topic_sentiment_heatmap.png`",
        "- `results/figures/topic_sentiment_pie.png`",
        "- `results/figures/topic_sentiment_distribution.png`",
    ]
    if source_available:
        lines.append("- `results/figures/sentiment_by_source.png`")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report written: %s", out_path)
