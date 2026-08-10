"""Reusable utilities for Phase 11 — Sentiment-Aware Topic Analysis."""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── Sentiment label thresholds (VADER compound score) ─────────────────────────
# Standard VADER thresholds: positive >= 0.05, negative <= -0.05, else neutral
POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05


def compound_to_label(compound: float) -> str:
    """Convert a VADER compound score to a sentiment label."""
    if compound >= POSITIVE_THRESHOLD:
        return "positive"
    elif compound <= NEGATIVE_THRESHOLD:
        return "negative"
    return "neutral"


# ── VADER scorer ──────────────────────────────────────────────────────────────

def load_vader() -> object:
    """Load and return a VADER SentimentIntensityAnalyzer instance."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    analyzer = SentimentIntensityAnalyzer()
    logger.info("VADER SentimentIntensityAnalyzer loaded.")
    return analyzer


def score_text_vader(text: str, analyzer: object) -> dict[str, float]:
    """Return VADER scores for a single text string.

    Returns
    -------
    dict with keys: compound, pos, neu, neg
    """
    if not isinstance(text, str) or not text.strip():
        return {"compound": 0.0, "pos": 0.0, "neu": 1.0, "neg": 0.0}
    scores = analyzer.polarity_scores(text)
    return {
        "compound": round(scores["compound"], 6),
        "pos":      round(scores["pos"], 6),
        "neu":      round(scores["neu"], 6),
        "neg":      round(scores["neg"], 6),
    }


# ── Batch scoring ─────────────────────────────────────────────────────────────

def score_dataframe(
    df: pd.DataFrame,
    text_col: str,
    analyzer: object,
) -> pd.DataFrame:
    """Score every row in *df* using VADER.

    Adds columns: sentiment, compound_score, positive_score,
                  neutral_score, negative_score.
    """
    records = []
    for text in df[text_col]:
        s = score_text_vader(str(text) if pd.notna(text) else "", analyzer)
        records.append(s)

    scores_df = pd.DataFrame(records)
    result = df.copy()
    result["compound_score"]  = scores_df["compound"].values
    result["positive_score"]  = scores_df["pos"].values
    result["neutral_score"]   = scores_df["neu"].values
    result["negative_score"]  = scores_df["neg"].values
    result["sentiment"]       = result["compound_score"].apply(compound_to_label)
    return result


# ── Topic-level aggregation ───────────────────────────────────────────────────

def aggregate_by_topic(
    doc_sentiment: pd.DataFrame,
    topic_labels: dict[int, str],
) -> pd.DataFrame:
    """Aggregate sentiment counts and averages per topic.

    Parameters
    ----------
    doc_sentiment:
        Must contain: dominant_topic, sentiment, compound_score,
                      positive_score, neutral_score, negative_score.
    topic_labels:
        {topic_id: label}

    Returns
    -------
    DataFrame with columns:
        topic_id, topic_label, positive_documents, neutral_documents,
        negative_documents, average_compound, average_positive,
        average_neutral, average_negative, document_count
    """
    rows = []
    for tid in sorted(doc_sentiment["dominant_topic"].unique()):
        sub = doc_sentiment[doc_sentiment["dominant_topic"] == tid]
        rows.append({
            "topic_id":           int(tid),
            "topic_label":        topic_labels.get(int(tid), f"Topic {tid}"),
            "positive_documents": int((sub["sentiment"] == "positive").sum()),
            "neutral_documents":  int((sub["sentiment"] == "neutral").sum()),
            "negative_documents": int((sub["sentiment"] == "negative").sum()),
            "average_compound":   round(float(sub["compound_score"].mean()), 6),
            "average_positive":   round(float(sub["positive_score"].mean()), 6),
            "average_neutral":    round(float(sub["neutral_score"].mean()), 6),
            "average_negative":   round(float(sub["negative_score"].mean()), 6),
            "document_count":     len(sub),
        })
    return pd.DataFrame(rows)


# ── Source-level aggregation ──────────────────────────────────────────────────

def aggregate_by_source(
    doc_sentiment: pd.DataFrame,
    topic_labels: dict[int, str],
) -> Optional[pd.DataFrame]:
    """Aggregate sentiment by source × topic.

    Returns None if source column is missing or all-NaN.
    """
    if "source" not in doc_sentiment.columns:
        logger.warning("No 'source' column — skipping source-wise aggregation.")
        return None
    if doc_sentiment["source"].isna().all():
        logger.warning("All source values are NaN — skipping source-wise aggregation.")
        return None

    rows = []
    for source, grp in doc_sentiment.groupby("source", dropna=True):
        for tid in sorted(grp["dominant_topic"].unique()):
            sub = grp[grp["dominant_topic"] == tid]
            rows.append({
                "source":           source,
                "topic":            int(tid),
                "topic_label":      topic_labels.get(int(tid), f"Topic {tid}"),
                "positive":         int((sub["sentiment"] == "positive").sum()),
                "neutral":          int((sub["sentiment"] == "neutral").sum()),
                "negative":         int((sub["sentiment"] == "negative").sum()),
                "average_sentiment": round(float(sub["compound_score"].mean()), 6),
            })
    return pd.DataFrame(rows) if rows else None


# ── Sentiment colour map ──────────────────────────────────────────────────────

SENTIMENT_COLORS = {
    "positive": "#2ecc71",
    "neutral":  "#3498db",
    "negative": "#e74c3c",
}
