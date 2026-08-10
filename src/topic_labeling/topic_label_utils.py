"""I/O and data-wrangling utilities for topic labeling.

All file paths are passed in as arguments — no hardcoded paths.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from .semantic_labeling import TopicLabelResult

logger = logging.getLogger(__name__)


def load_topic_terms(lda_topics_path: str | Path, top_n: int = 10) -> pd.DataFrame:
    """Load lda_topics.csv and return the top-N words per topic.

    Parameters
    ----------
    lda_topics_path : path-like
        Path to ``results/tables/lda_topics.csv``.
    top_n : int
        Maximum rank to include (default 10).

    Returns
    -------
    pd.DataFrame
        Columns: topic_id, rank, word, probability
    """
    path = Path(lda_topics_path)
    if not path.exists():
        raise FileNotFoundError(f"lda_topics.csv not found: {path}")

    df = pd.read_csv(path)
    required = {"topic_id", "rank", "word"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"lda_topics.csv is missing columns: {missing}")

    return df[df["rank"].le(top_n)].copy().reset_index(drop=True)


def build_topic_phrase(topic_terms: pd.DataFrame, topic_id: int, top_n: int = 10) -> str:
    """Join the top-N words of a topic into a single space-separated phrase.

    Underscores in bigram/trigram tokens are replaced with spaces so the
    sentence transformer treats them as natural language.

    Parameters
    ----------
    topic_terms : pd.DataFrame
        Output of :func:`load_topic_terms`.
    topic_id : int
        The topic whose words to join.
    top_n : int
        Maximum number of words to include.

    Returns
    -------
    str
        E.g. ``"lecture work help revisit online learn"``.
    """
    rows = (
        topic_terms[topic_terms["topic_id"].eq(topic_id)]
        .sort_values("rank")
        .head(top_n)
    )
    words = [str(w).replace("_", " ") for w in rows["word"].tolist()]
    return " ".join(words)


def merge_manual_labels(
    label_results: list[TopicLabelResult],
    manual_labels_path: str | Path | None,
) -> pd.DataFrame:
    """Build the topic_labels DataFrame and apply manual overrides if available.

    Manual label file format (CSV):
        topic_id, manual_label

    Priority: manual_label > automatic_label.

    Parameters
    ----------
    label_results : list[TopicLabelResult]
        Output of :meth:`SemanticLabeler.label_topics`.
    manual_labels_path : path-like or None
        Path to ``results/tables/manual_topic_labels.csv``.
        If the file does not exist, manual_label column is left empty.

    Returns
    -------
    pd.DataFrame
        Columns: topic_id, top_words, automatic_label, manual_label,
                 final_label, confidence_score
    """
    rows = [
        {
            "topic_id":        r.topic_id,
            "top_words":       r.top_words,
            "automatic_label": r.automatic_label,
            "manual_label":    "",
            "final_label":     r.automatic_label,
            "confidence_score": round(r.confidence_score, 6),
        }
        for r in label_results
    ]
    df = pd.DataFrame(rows)

    if manual_labels_path is not None:
        path = Path(manual_labels_path)
        if path.exists():
            manual = pd.read_csv(path)
            if {"topic_id", "manual_label"}.issubset(manual.columns):
                manual = manual[["topic_id", "manual_label"]].dropna(subset=["manual_label"])
                manual["manual_label"] = manual["manual_label"].astype(str).str.strip()
                df = df.merge(
                    manual.rename(columns={"manual_label": "_manual"}),
                    on="topic_id", how="left",
                )
                mask = df["_manual"].notna() & df["_manual"].ne("")
                df.loc[mask, "manual_label"] = df.loc[mask, "_manual"]
                df.loc[mask, "final_label"]  = df.loc[mask, "_manual"]
                df.drop(columns=["_manual"], inplace=True)
                logger.info("Applied %d manual label override(s).", int(mask.sum()))
            else:
                logger.warning(
                    "manual_topic_labels.csv found but missing required columns "
                    "(topic_id, manual_label). Skipping manual overrides."
                )
        else:
            logger.info("No manual_topic_labels.csv found at %s. Skipping.", path)

    return df


def save_topic_labels(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save the topic labels DataFrame to CSV.

    Parameters
    ----------
    df : pd.DataFrame
        Output of :func:`merge_manual_labels`.
    output_path : path-like
        Destination path, e.g. ``results/tables/topic_labels.csv``.

    Returns
    -------
    Path
        Resolved output path.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved topic labels to %s", path)
    return path
