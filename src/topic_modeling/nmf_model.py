"""NMF topic model using scikit-learn TF-IDF."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer


def train_nmf(
    texts: list[str],
    num_topics: int,
    random_state: int = 42,
    max_features: int = 5000,
) -> dict:
    """Train NMF and return model artifacts."""
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")
    t0 = perf_counter()
    tfidf_matrix = vectorizer.fit_transform(texts)
    model = NMF(n_components=num_topics, random_state=random_state, max_iter=400)
    doc_topic = model.fit_transform(tfidf_matrix)
    training_time = perf_counter() - t0

    feature_names = vectorizer.get_feature_names_out()
    return {
        "model": model,
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "doc_topic": doc_topic,
        "feature_names": feature_names,
        "training_time": training_time,
        "num_topics": num_topics,
    }


def extract_nmf_topics(artifacts: dict, top_n: int = 10) -> pd.DataFrame:
    """Extract top-N words per NMF topic."""
    model = artifacts["model"]
    feature_names = artifacts["feature_names"]
    rows = []
    for tid, component in enumerate(model.components_):
        top_indices = component.argsort()[::-1][:top_n]
        for rank, idx in enumerate(top_indices, start=1):
            rows.append({
                "topic_id": tid,
                "rank": rank,
                "word": feature_names[idx],
                "weight": float(component[idx]),
            })
    return pd.DataFrame(rows)


def nmf_topic_diversity(topic_terms: pd.DataFrame, top_n: int = 10) -> float:
    sel = topic_terms[topic_terms["rank"].le(top_n)]
    words = sel["word"].astype(str).tolist()
    return len(set(words)) / len(words) if words else float("nan")
