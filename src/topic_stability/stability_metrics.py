"""Metric calculations for topic stability analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Compute Jaccard similarity between two topic-term sets."""
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    if not union:
        return 0.0
    return round(float(len(set_a & set_b) / len(union)), 6)


def topic_overlap_ratio(set_a: set[str], set_b: set[str]) -> float:
    """Return the overlap ratio between two topic-term sets."""
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return round(float(len(set_a & set_b) / max(len(set_a), len(set_b))), 6)


def compute_topic_level_stability(
    reference_terms: dict[int, set[str]],
    candidate_terms: dict[int, set[str]],
    seed: int,
) -> pd.DataFrame:
    """Compare each candidate topic with the best-matching reference topic."""
    rows: list[dict[str, Any]] = []
    for topic_id in sorted(candidate_terms):
        candidate_set = candidate_terms[topic_id]
        best_match_id = None
        best_jaccard = -1.0
        best_reference_terms: set[str] | None = None
        for reference_topic_id, reference_set in reference_terms.items():
            similarity = jaccard_similarity(candidate_set, reference_set)
            if similarity > best_jaccard:
                best_jaccard = similarity
                best_match_id = int(reference_topic_id)
                best_reference_terms = reference_set
        if best_match_id is None or best_reference_terms is None:
            overlap = 0.0
            stability_score = 0.0
        else:
            overlap = topic_overlap_ratio(candidate_set, best_reference_terms)
            stability_score = round(float(np.mean([best_jaccard, overlap])), 6)
        rows.append(
            {
                "seed": int(seed),
                "topic_id": int(topic_id),
                "matched_reference_topic": int(best_match_id) if best_match_id is not None else -1,
                "jaccard_similarity": round(float(best_jaccard), 6),
                "topic_overlap": overlap,
                "stability_score": stability_score,
            }
        )
    return pd.DataFrame(rows)


def summarize_stability(stability_df: pd.DataFrame) -> pd.DataFrame:
    """Create a per-seed stability summary table."""
    if stability_df.empty:
        return pd.DataFrame(columns=["seed", "average_stability", "minimum_stability", "maximum_stability", "standard_deviation"])

    grouped = stability_df.groupby("seed")["stability_score"]
    summary = (
        pd.DataFrame(
            {
                "seed": grouped.count().index,
                "average_stability": grouped.mean(),
                "minimum_stability": grouped.min(),
                "maximum_stability": grouped.max(),
                "standard_deviation": grouped.std(),
            }
        )
        .reset_index(drop=True)
        .round(6)
    )
    return summary.sort_values("seed").reset_index(drop=True)
