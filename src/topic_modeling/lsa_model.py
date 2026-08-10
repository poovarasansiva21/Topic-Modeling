"""LSA topic model using TF-IDF + TruncatedSVD."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline


def train_lsa(
    texts: list[str],
    num_topics: int,
    random_state: int = 42,
    max_features: int = 5000,
) -> dict:
    """Train LSA and return model artifacts."""
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")
    t0 = perf_counter()
    tfidf_matrix = vectorizer.fit_transform(texts)
    svd = TruncatedSVD(n_components=num_topics, random_state=random_state)
    normalizer = Normalizer(copy=False)
    lsa_pipeline = make_pipeline(svd, normalizer)
    doc_topic = lsa_pipeline.fit_transform(tfidf_matrix)
    training_time = perf_counter() - t0

    feature_names = vectorizer.get_feature_names_out()
    return {
        "svd": svd,
        "pipeline": lsa_pipeline,
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "doc_topic": doc_topic,
        "feature_names": feature_names,
        "training_time": training_time,
        "num_topics": num_topics,
    }


def extract_lsa_topics(artifacts: dict, top_n: int = 10) -> pd.DataFrame:
    """Extract top-N words per LSA topic (by absolute component weight)."""
    svd = artifacts["svd"]
    feature_names = artifacts["feature_names"]
    rows = []
    for tid, component in enumerate(svd.components_):
        top_indices = np.abs(component).argsort()[::-1][:top_n]
        for rank, idx in enumerate(top_indices, start=1):
            rows.append({
                "topic_id": tid,
                "rank": rank,
                "word": feature_names[idx],
                "weight": float(component[idx]),
            })
    return pd.DataFrame(rows)


def lsa_topic_diversity(topic_terms: pd.DataFrame, top_n: int = 10) -> float:
    sel = topic_terms[topic_terms["rank"].le(top_n)]
    words = sel["word"].astype(str).tolist()
    return len(set(words)) / len(words) if words else float("nan")
