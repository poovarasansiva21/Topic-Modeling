"""Baseline LDA model training and export helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import pandas as pd
from gensim import corpora
from gensim.models import LdaModel

from .dictionary import build_corpus, build_dictionary, load_token_sequences, save_corpus, save_dictionary


@dataclass
class LdaTrainingResult:
    """Container for the trained baseline LDA outputs."""

    model: LdaModel
    dictionary: corpora.Dictionary
    corpus: list[list[tuple[int, int]]]
    topic_table: pd.DataFrame
    document_topic_table: pd.DataFrame
    training_seconds: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def train_lda_model(
    token_sequences: list[list[str]],
    num_topics: int,
    random_state: int = 42,
    passes: int = 10,
    iterations: int = 100,
    alpha: str | float = "auto",
    eta: str | float = "auto",
    no_below: int = 2,
    no_above: float = 0.5,
    keep_n: int | None = None,
) -> tuple[LdaModel, corpora.Dictionary, list[list[tuple[int, int]]], float]:
    """Train a baseline gensim LDA model."""

    dictionary = build_dictionary(token_sequences, no_below=no_below, no_above=no_above, keep_n=keep_n)
    corpus = build_corpus(token_sequences, dictionary)

    start_time = perf_counter()
    model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        random_state=random_state,
        passes=passes,
        iterations=iterations,
        alpha=alpha,
        eta=eta,
        minimum_probability=0.0,
        eval_every=None,
    )
    training_seconds = perf_counter() - start_time
    return model, dictionary, corpus, training_seconds


def extract_topic_terms(model: LdaModel, top_n: int = 10) -> pd.DataFrame:
    """Extract top terms and probabilities for each topic."""

    rows = []
    for topic_id in range(model.num_topics):
        for rank, (word, probability) in enumerate(model.show_topic(topicid=topic_id, topn=top_n), start=1):
            rows.append(
                {
                    "topic_id": topic_id,
                    "rank": rank,
                    "word": word,
                    "probability": float(probability),
                }
            )
    return pd.DataFrame(rows)


def extract_document_topic_distribution(
    model: LdaModel,
    corpus: list[list[tuple[int, int]]],
    document_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Extract per-document topic probabilities and dominant topics."""

    rows = []
    for document_index, bow_document in enumerate(corpus):
        topic_distribution = dict(model.get_document_topics(bow_document, minimum_probability=0.0))
        row = {f"topic_{topic_id}": float(topic_distribution.get(topic_id, 0.0)) for topic_id in range(model.num_topics)}
        dominant_topic = max(topic_distribution.items(), key=lambda item: item[1]) if topic_distribution else (-1, 0.0)
        row["dominant_topic"] = int(dominant_topic[0])
        row["dominant_probability"] = float(dominant_topic[1])
        row["document_index"] = document_index
        if document_ids is not None and document_index < len(document_ids):
            row["document_id"] = document_ids[document_index]
        rows.append(row)
    return pd.DataFrame(rows)


def train_and_export_lda(
    df: pd.DataFrame,
    output_dir: str | Path,
    num_topics: int = 5,
    random_state: int = 42,
    passes: int = 10,
    iterations: int = 100,
    alpha: str | float = "auto",
    eta: str | float = "auto",
    no_below: int = 2,
    no_above: float = 0.5,
    keep_n: int | None = None,
    top_n: int = 10,
) -> LdaTrainingResult:
    """Train LDA and save dictionary, corpus, and model artifacts."""

    token_sequences = load_token_sequences(df)
    model, dictionary, corpus, training_seconds = train_lda_model(
        token_sequences=token_sequences,
        num_topics=num_topics,
        random_state=random_state,
        passes=passes,
        iterations=iterations,
        alpha=alpha,
        eta=eta,
        no_below=no_below,
        no_above=no_above,
        keep_n=keep_n,
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    save_dictionary(dictionary, output_path / "lda_dictionary.gensim")
    save_corpus(corpus, output_path / "lda_corpus.mm")
    model.save(str(output_path / "lda_model.gensim"))

    topic_table = extract_topic_terms(model, top_n=top_n)
    document_topic_table = extract_document_topic_distribution(model, corpus, document_ids=df["id"].astype(str).tolist() if "id" in df.columns else None)

    return LdaTrainingResult(
        model=model,
        dictionary=dictionary,
        corpus=corpus,
        topic_table=topic_table,
        document_topic_table=document_topic_table,
        training_seconds=training_seconds,
    )
