"""Dictionary and corpus helpers for baseline LDA training."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from gensim import corpora
from gensim.corpora import MmCorpus


def load_token_sequences(df: pd.DataFrame, token_column: str = "tokens_lda") -> list[list[str]]:
    """Convert a dataframe token column into token sequences for gensim."""

    if token_column not in df.columns:
        raise KeyError(f"Missing required token column: {token_column}")

    token_sequences: list[list[str]] = []
    for token_text in df[token_column].fillna("").astype(str).tolist():
        tokens = [token for token in token_text.split() if token]
        token_sequences.append(tokens)
    return token_sequences


def build_dictionary(
    token_sequences: list[list[str]],
    no_below: int = 2,
    no_above: float = 0.5,
    keep_n: int | None = None,
) -> corpora.Dictionary:
    """Build and filter a gensim dictionary from token sequences."""

    dictionary = corpora.Dictionary(token_sequences)
    dictionary.filter_extremes(no_below=no_below, no_above=no_above, keep_n=keep_n)
    return dictionary


def build_corpus(token_sequences: list[list[str]], dictionary: corpora.Dictionary) -> list[list[tuple[int, int]]]:
    """Convert token sequences into bag-of-words documents."""

    return [dictionary.doc2bow(tokens) for tokens in token_sequences]


def save_dictionary(dictionary: corpora.Dictionary, output_path: str | Path) -> Path:
    """Save a gensim dictionary to disk."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dictionary.save(str(path))
    return path


def save_corpus(corpus: list[list[tuple[int, int]]], output_path: str | Path) -> Path:
    """Serialize a corpus in Matrix Market format."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    MmCorpus.serialize(str(path), corpus)
    return path
