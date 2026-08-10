"""BERTopic wrapper with graceful fallback when bertopic is not installed."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import pandas as pd

BERTOPIC_AVAILABLE = False
_import_error: str = ""

try:
    from bertopic import BERTopic  # type: ignore
    BERTOPIC_AVAILABLE = True
except ImportError as exc:
    _import_error = str(exc)


def bertopic_available() -> bool:
    return BERTOPIC_AVAILABLE


def bertopic_unavailable_reason() -> str:
    return _import_error


def train_bertopic(
    texts: list[str],
    num_topics: int | None = None,
    random_state: int = 42,
) -> dict:
    """Train BERTopic. Raises RuntimeError if bertopic is not installed."""
    if not BERTOPIC_AVAILABLE:
        raise RuntimeError(
            f"BERTopic is not installed: {_import_error}. "
            "Install with: pip install bertopic"
        )
    t0 = perf_counter()
    nr_topics = num_topics if num_topics and num_topics > 0 else "auto"
    model = BERTopic(nr_topics=nr_topics, calculate_probabilities=True,
                     verbose=False)
    topics, probs = model.fit_transform(texts)
    training_time = perf_counter() - t0
    return {
        "model": model,
        "topics": topics,
        "probs": probs,
        "training_time": training_time,
        "num_topics": len(set(t for t in topics if t != -1)),
    }


def extract_bertopic_topics(artifacts: dict, top_n: int = 10) -> pd.DataFrame:
    model = artifacts["model"]
    rows = []
    topic_info = model.get_topics()
    for tid, word_scores in topic_info.items():
        if tid == -1:
            continue
        for rank, (word, score) in enumerate(word_scores[:top_n], start=1):
            rows.append({
                "topic_id": int(tid),
                "rank": rank,
                "word": word,
                "weight": float(score),
            })
    return pd.DataFrame(rows)
