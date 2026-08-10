"""Pairwise source comparison helpers for Phase 12."""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


def summarise_source_profiles(
    dist_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
    topic_labels: dict[int, str],
) -> dict[str, dict]:
    """Build a per-source profile dict for report generation.

    Returns
    -------
    {source: {
        "document_count": int,
        "dominant_topic_id": int,
        "dominant_topic_label": str,
        "topic_ids": list[int],
        "avg_sentiment": float,
        "top_sentiment": str,   # positive | neutral | negative
    }}
    """
    profiles: dict[str, dict] = {}

    for source, grp in dist_df.groupby("source"):
        dominant_row = grp.loc[grp["document_count"].idxmax()]
        total_docs   = int(grp["document_count"].sum())

        # sentiment for this source
        sent_sub = sentiment_df[sentiment_df["source"] == source] if sentiment_df is not None else pd.DataFrame()
        if not sent_sub.empty:
            avg_sent = float(sent_sub["average_sentiment"].mean())
            pos = int(sent_sub["positive"].sum())
            neu = int(sent_sub["neutral"].sum())
            neg = int(sent_sub["negative"].sum())
            top_sent = max(
                [("positive", pos), ("neutral", neu), ("negative", neg)],
                key=lambda x: x[1],
            )[0]
        else:
            avg_sent = 0.0
            top_sent = "unknown"

        profiles[str(source)] = {
            "document_count":       total_docs,
            "dominant_topic_id":    int(dominant_row["topic_id"]),
            "dominant_topic_label": str(dominant_row["topic_label"]),
            "topic_ids":            sorted(grp["topic_id"].tolist()),
            "avg_sentiment":        round(avg_sent, 4),
            "top_sentiment":        top_sent,
        }

    return profiles


def single_source_note() -> str:
    """Return a standard note when only one source is present."""
    return (
        "Multi-source comparison requires datasets from multiple platforms. "
        "Only one source was detected in the current dataset. "
        "Pairwise similarity metrics (Jaccard, cosine) cannot be computed. "
        "Please provide a dataset with documents from at least two distinct sources."
    )
