"""Model comparison utilities for LDA vs NMF vs LSA vs BERTopic."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from gensim import corpora
from gensim.models import CoherenceModel, LdaModel


def _topic_diversity(topic_terms: pd.DataFrame, top_n: int = 10) -> float:
    sel = topic_terms[topic_terms["rank"].le(top_n)]
    words = sel["word"].astype(str).tolist()
    return len(set(words)) / len(words) if words else float("nan")


def sklearn_topic_coherence_cv(
    topic_terms: pd.DataFrame,
    token_sequences: list[list[str]],
    dictionary: corpora.Dictionary,
    word_col: str = "word",
    processes: int = 1,
) -> float:
    """Compute mean c_v coherence for an sklearn model's topic terms."""
    topics_words: list[list[str]] = []
    for tid in sorted(topic_terms["topic_id"].unique()):
        words = (
            topic_terms[topic_terms["topic_id"] == tid]
            .sort_values("rank")[word_col]
            .tolist()
        )
        topics_words.append(words)

    # Filter words to those in the dictionary to avoid KeyErrors
    filtered = []
    for words in topics_words:
        filtered.append([w for w in words if w in dictionary.token2id])

    if not any(filtered):
        return float("nan")

    try:
        cm = CoherenceModel(
            topics=filtered,
            texts=token_sequences,
            dictionary=dictionary,
            coherence="c_v",
            processes=processes,
        )
        return float(cm.get_coherence())
    except Exception:
        return float("nan")


def build_comparison_table(rows: list[dict]) -> pd.DataFrame:
    """Build the model_comparison.csv DataFrame from a list of result dicts."""
    cols = ["model", "K", "coherence_cv", "topic_diversity_at_10",
            "training_time_seconds", "num_topics", "notes"]
    df = pd.DataFrame(rows)
    for col in cols:
        if col not in df.columns:
            df[col] = "Not applicable"
    return df[cols]


def save_comparison_outputs(
    comparison_df: pd.DataFrame,
    nmf_topics: pd.DataFrame,
    lsa_topics: pd.DataFrame,
    bertopic_topics: pd.DataFrame | None,
    output_tables_dir: Path,
    output_figures_dir: Path,
    summary_path: Path,
) -> dict[str, Path]:
    output_tables_dir.mkdir(parents=True, exist_ok=True)
    output_figures_dir.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}

    comp_path = output_tables_dir / "model_comparison.csv"
    comparison_df.to_csv(comp_path, index=False)
    paths["model_comparison"] = comp_path

    nmf_path = output_tables_dir / "nmf_topics.csv"
    nmf_topics.to_csv(nmf_path, index=False)
    paths["nmf_topics"] = nmf_path

    lsa_path = output_tables_dir / "lsa_topics.csv"
    lsa_topics.to_csv(lsa_path, index=False)
    paths["lsa_topics"] = lsa_path

    if bertopic_topics is not None and not bertopic_topics.empty:
        bt_path = output_tables_dir / "bertopic_topics.csv"
        bertopic_topics.to_csv(bt_path, index=False)
        paths["bertopic_topics"] = bt_path

    paths["summary"] = summary_path
    return paths
