"""Tokenization and n-gram helpers for LDA preprocessing."""

from __future__ import annotations

import re
from collections.abc import Iterable

TOKEN_PATTERN = re.compile(r"[a-zA-Z][a-zA-Z'’-]*")


def tokenize_text(text: str) -> list[str]:
    """Tokenize normalized text into lowercased word tokens."""

    if not text:
        return []
    return [token.lower().replace("’", "'") for token in TOKEN_PATTERN.findall(text)]


def build_ngrams(tokens: list[str], min_n: int = 2, max_n: int = 3) -> list[str]:
    """Build bigram and trigram tokens from a token sequence."""

    ngram_tokens: list[str] = []
    if not tokens:
        return ngram_tokens

    upper_n = max(min_n, max_n)
    lower_n = min(min_n, max_n)
    for n in range(lower_n, upper_n + 1):
        if n <= 1 or len(tokens) < n:
            continue
        for start_index in range(len(tokens) - n + 1):
            ngram_tokens.append("_".join(tokens[start_index : start_index + n]))
    return ngram_tokens


def flatten_token_sequences(token_sequences: Iterable[list[str]]) -> list[str]:
    """Flatten token sequences into a single list for frequency analysis."""

    flattened: list[str] = []
    for sequence in token_sequences:
        flattened.extend(sequence)
    return flattened
