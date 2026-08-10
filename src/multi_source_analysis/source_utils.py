"""Reusable utilities for Phase 12 — Multi-Source Topic Comparison."""

from __future__ import annotations

import logging
from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Source detection ──────────────────────────────────────────────────────────

_SOURCE_CANDIDATES = [
    "source", "platform", "dataset", "website",
    "origin", "provider",
]


def detect_source_column(df: pd.DataFrame) -> Optional[str]:
    """Return the first matching source-like column name, else None."""
    for col in _SOURCE_CANDIDATES:
        if col in df.columns:
            return col
    return None


# ── Topic distribution per source ────────────────────────────────────────────

def compute_source_topic_distribution(
    doc_topic: pd.DataFrame,
    topic_labels: dict[int, str],
    source_col: str = "source",
) -> pd.DataFrame:
    """Compute document count and relative frequency per (source, topic).

    Parameters
    ----------
    doc_topic:
        Must contain: document_id, dominant_topic, source_col.
    topic_labels:
        {topic_id: label}

    Returns
    -------
    DataFrame with columns:
        source, topic_id, topic_label, document_count, percentage
    """
    rows = []
    for source, grp in doc_topic.groupby(source_col, dropna=True):
        total = len(grp)
        for tid, sub in grp.groupby("dominant_topic"):
            count = len(sub)
            rows.append({
                "source":         str(source),
                "topic_id":       int(tid),
                "topic_label":    topic_labels.get(int(tid), f"Topic {tid}"),
                "document_count": count,
                "percentage":     round(100.0 * count / total, 4),
            })
    df = pd.DataFrame(rows)
    return df.sort_values(["source", "topic_id"]).reset_index(drop=True)


# ── Source similarity metrics ─────────────────────────────────────────────────

def _topic_vector(
    dist_df: pd.DataFrame,
    source: str,
    all_topics: list[int],
) -> np.ndarray:
    """Return a relative-frequency vector for *source* over *all_topics*."""
    sub = dist_df[dist_df["source"] == source].set_index("topic_id")
    vec = np.array([
        sub.loc[t, "percentage"] / 100.0 if t in sub.index else 0.0
        for t in all_topics
    ], dtype=float)
    return vec


def jaccard_similarity(set_a: set, set_b: set) -> float:
    """Jaccard similarity between two sets of topic IDs."""
    if not set_a and not set_b:
        return 1.0
    intersection = len(set_a & set_b)
    union        = len(set_a | set_b)
    return round(intersection / union, 6) if union > 0 else 0.0


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Cosine similarity between two frequency vectors."""
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return round(float(np.dot(vec_a, vec_b) / (norm_a * norm_b)), 6)


def compute_source_similarity(
    dist_df: pd.DataFrame,
    topic_labels: dict[int, str],
) -> pd.DataFrame:
    """Compute pairwise Jaccard and cosine similarity between all source pairs.

    Returns
    -------
    DataFrame with columns:
        source_A, source_B, jaccard_similarity, cosine_similarity,
        shared_topics, unique_topics
    """
    sources    = sorted(dist_df["source"].unique().tolist())
    all_topics = sorted(dist_df["topic_id"].unique().tolist())

    if len(sources) < 2:
        logger.warning("Only one source found — pairwise comparison not possible.")
        return pd.DataFrame(columns=[
            "source_A", "source_B", "jaccard_similarity",
            "cosine_similarity", "shared_topics", "unique_topics",
        ])

    rows = []
    for src_a, src_b in combinations(sources, 2):
        topics_a = set(dist_df[dist_df["source"] == src_a]["topic_id"].tolist())
        topics_b = set(dist_df[dist_df["source"] == src_b]["topic_id"].tolist())

        shared  = sorted(topics_a & topics_b)
        unique  = sorted((topics_a | topics_b) - (topics_a & topics_b))

        vec_a = _topic_vector(dist_df, src_a, all_topics)
        vec_b = _topic_vector(dist_df, src_b, all_topics)

        rows.append({
            "source_A":          src_a,
            "source_B":          src_b,
            "jaccard_similarity": jaccard_similarity(topics_a, topics_b),
            "cosine_similarity":  cosine_similarity(vec_a, vec_b),
            "shared_topics":     ", ".join(
                topic_labels.get(t, f"T{t}") for t in shared
            ) or "None",
            "unique_topics":     ", ".join(
                topic_labels.get(t, f"T{t}") for t in unique
            ) or "None",
        })

    return pd.DataFrame(rows)


# ── Network edge builder ──────────────────────────────────────────────────────

def build_network_edges(
    dist_df: pd.DataFrame,
    topic_labels: dict[int, str],
) -> tuple[list[dict], list[dict]]:
    """Build node and edge lists for the source-topic network figure.

    Returns
    -------
    nodes : list of {id, label, kind}   kind = 'source' | 'topic'
    edges : list of {source, target, weight}
    """
    nodes: list[dict] = []
    edges: list[dict] = []

    seen_sources: set[str] = set()
    seen_topics:  set[int] = set()

    for _, row in dist_df.iterrows():
        src = str(row["source"])
        tid = int(row["topic_id"])
        wt  = float(row["percentage"]) / 100.0

        if src not in seen_sources:
            nodes.append({"id": src, "label": src, "kind": "source"})
            seen_sources.add(src)
        if tid not in seen_topics:
            lbl = topic_labels.get(tid, f"Topic {tid}")
            nodes.append({"id": f"T{tid}", "label": lbl, "kind": "topic"})
            seen_topics.add(tid)

        edges.append({"source": src, "target": f"T{tid}", "weight": wt})

    return nodes, edges
