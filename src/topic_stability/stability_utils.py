"""Utilities for topic stability analysis."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from gensim.models import LdaModel

from src.config import PROJECT_ROOT, PROCESSED_DATA_DIR, RESULTS_DIR
from src.topic_modeling.dictionary import load_token_sequences
from src.topic_modeling.lda_model import train_lda_model

logger = logging.getLogger(__name__)

DEFAULT_SEEDS = [42, 100, 123, 500, 999]
DEFAULT_TOP_N = 10


def load_processed_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load the processed dataset used for LDA training."""
    dataset_path = Path(path) if path is not None else PROCESSED_DATA_DIR / "preprocessed_dataset.csv"
    dataset = pd.read_csv(dataset_path)
    if "tokens_lda" not in dataset.columns:
        raise KeyError("The processed dataset is missing the tokens_lda column.")
    return dataset


def load_topic_labels(path: str | Path | None = None) -> dict[int, str]:
    """Load the existing topic-label mapping."""
    labels_path = Path(path) if path is not None else RESULTS_DIR / "tables" / "topic_labels.csv"
    labels_df = pd.read_csv(labels_path)
    return {
        int(row["topic_id"]): str(row["final_label"]).strip() if str(row["final_label"]).strip() else f"Topic {int(row['topic_id'])}"
        for _, row in labels_df.iterrows()
    }


def get_selected_k(topic_labels: dict[int, str]) -> int:
    """Return the selected topic count using the current label mapping."""
    return max(1, len(topic_labels))


def load_reference_model(path: str | Path | None = None) -> LdaModel:
    """Load the existing production LDA model without modifying it."""
    model_path = Path(path) if path is not None else PROJECT_ROOT / "models" / "lda" / "lda_model.gensim"
    if not model_path.exists():
        raise FileNotFoundError(f"Reference LDA model not found: {model_path}")
    return LdaModel.load(str(model_path))


def build_topic_term_sets(model: LdaModel, top_n: int = DEFAULT_TOP_N) -> dict[int, set[str]]:
    """Create a topic-to-term-set mapping from a gensim LDA model."""
    topic_terms: dict[int, set[str]] = {}
    for topic_id in range(model.num_topics):
        terms = [word for word, _ in model.show_topic(topicid=topic_id, topn=top_n)]
        topic_terms[int(topic_id)] = set(terms)
    return topic_terms


def train_seeded_models(
    token_sequences: list[list[str]],
    num_topics: int,
    seeds: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Train temporary LDA models using the requested seeds."""
    seed_list = list(seeds or DEFAULT_SEEDS)
    models: list[dict[str, Any]] = []
    for seed in seed_list:
        model, _, _, training_seconds = train_lda_model(
            token_sequences=token_sequences,
            num_topics=num_topics,
            random_state=seed,
            passes=10,
            iterations=100,
            alpha="auto",
            eta="auto",
            no_below=2,
            no_above=0.5,
            keep_n=None,
        )
        models.append(
            {
                "seed": int(seed),
                "model": model,
                "training_seconds": float(training_seconds),
            }
        )
    return models
