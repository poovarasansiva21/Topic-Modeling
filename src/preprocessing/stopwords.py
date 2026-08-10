"""Configurable stopword handling for general and domain-specific filtering."""

from __future__ import annotations

from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

PROTECTED_NEGATIONS = {"not", "no", "never"}
DEFAULT_DOMAIN_STOPWORDS_PATH = Path(__file__).resolve().with_name("domain_stopwords.txt")


def get_default_stopwords() -> set[str]:
    """Return a standard stopword set while preserving negations."""

    stopwords = set(ENGLISH_STOP_WORDS)
    return {word for word in stopwords if word not in PROTECTED_NEGATIONS}


def load_domain_stopwords(file_path: str | Path | None = None) -> set[str]:
    """Load domain-specific stopwords from a text file.

    Lines beginning with '#' are ignored.
    """

    path = Path(file_path) if file_path is not None else DEFAULT_DOMAIN_STOPWORDS_PATH
    if not path.exists():
        return set()

    stopwords: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        candidate = line.strip().lower()
        if not candidate or candidate.startswith("#"):
            continue
        if candidate not in PROTECTED_NEGATIONS:
            stopwords.add(candidate)
    return stopwords


def suggest_domain_stopwords(
    token_frequencies: dict[str, int],
    document_count: int,
    minimum_frequency: int = 10,
    maximum_document_ratio: float = 0.6,
    protected_terms: set[str] | None = None,
) -> list[tuple[str, int]]:
    """Suggest candidate domain stopwords based on corpus frequency.

    The function is intentionally conservative: it flags frequent terms for review
    and does not remove them automatically.
    """

    protected = set(protected_terms or set()) | PROTECTED_NEGATIONS
    candidates: list[tuple[str, int]] = []
    for term, frequency in sorted(token_frequencies.items(), key=lambda item: (-item[1], item[0])):
        if term in protected:
            continue
        if frequency < minimum_frequency:
            continue
        if document_count > 0 and (frequency / document_count) < maximum_document_ratio:
            continue
        candidates.append((term, frequency))
    return candidates
