"""End-to-end preprocessing pipeline for sentiment and LDA inputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from collections import Counter
import re

import pandas as pd

from .lemmatizer import lemmatize_token
from .stopwords import get_default_stopwords, load_domain_stopwords, suggest_domain_stopwords
from .text_cleaner import clean_text
from .tokenizer import build_ngrams, tokenize_text

MIN_TOKEN_LENGTH = 3
DEFAULT_BIGRAMS = True
DEFAULT_TRIGRAMS = True


@dataclass
class PreprocessingResult:
    """Container for the processed dataframe and summary metrics."""

    dataframe: pd.DataFrame
    statistics: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _ensure_required_columns(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    for column_name in ["id", "text", "source", "date", "rating", "course", "platform", "language"]:
        if column_name not in working.columns:
            working[column_name] = pd.NA
    return working


def _should_keep_token(token: str, stopwords: set[str], min_length: int = MIN_TOKEN_LENGTH) -> bool:
    if len(token) < min_length:
        return False
    if token.isdigit():
        return False
    if re.fullmatch(r"[_\W]+", token):
        return False
    return token not in stopwords


def _preprocess_row(
    text_value: str,
    stopwords: set[str],
    use_bigrams: bool,
    use_trigrams: bool,
) -> tuple[str, list[str]]:
    text_value = "" if text_value is None else str(text_value)
    cleaned_text = clean_text(text_value)
    tokens = tokenize_text(cleaned_text)
    lemmatized_tokens = [lemmatize_token(token) for token in tokens]
    filtered_tokens = [token for token in lemmatized_tokens if _should_keep_token(token, stopwords)]

    ngram_tokens: list[str] = []
    if use_bigrams or use_trigrams:
        if use_bigrams:
            ngram_tokens.extend(build_ngrams(filtered_tokens, min_n=2, max_n=2))
        if use_trigrams:
            ngram_tokens.extend(build_ngrams(filtered_tokens, min_n=3, max_n=3))

    tokens_lda = filtered_tokens + ngram_tokens
    return cleaned_text, tokens_lda


def preprocess_dataframe(
    df: pd.DataFrame,
    domain_stopwords_path: str | Path | None = None,
    use_bigrams: bool = DEFAULT_BIGRAMS,
    use_trigrams: bool = DEFAULT_TRIGRAMS,
) -> PreprocessingResult:
    """Apply cleaning, tokenization, stopword filtering, and lemmatization."""

    working = _ensure_required_columns(df)
    stopwords = get_default_stopwords() | load_domain_stopwords(domain_stopwords_path)

    cleaned_text_values: list[str] = []
    token_sequences: list[list[str]] = []
    for text_value in working["text"].tolist():
        cleaned_text, tokens_lda = _preprocess_row(
            text_value=text_value,
            stopwords=stopwords,
            use_bigrams=use_bigrams,
            use_trigrams=use_trigrams,
        )
        cleaned_text_values.append(cleaned_text)
        token_sequences.append(tokens_lda)

    working["clean_text"] = cleaned_text_values
    working["tokens_lda"] = [" ".join(tokens) for tokens in token_sequences]

    token_lengths = [len(tokens) for tokens in token_sequences]
    original_lengths = working["text"].fillna("").astype(str).str.len()
    clean_lengths = working["clean_text"].str.len()

    all_tokens = [token for tokens in token_sequences for token in tokens]
    token_frequencies = Counter(all_tokens)
    candidate_domain_stopwords = suggest_domain_stopwords(
        token_frequencies=dict(token_frequencies),
        document_count=int(len(working)),
        protected_terms={"online", "learning", "education", "course", "student"},
    )

    statistics = {
        "input_records": int(len(df)),
        "output_records": int(len(working)),
        "average_original_text_length": float(original_lengths.mean()) if len(working) else 0.0,
        "median_original_text_length": float(original_lengths.median()) if len(working) else 0.0,
        "average_clean_text_length": float(clean_lengths.mean()) if len(working) else 0.0,
        "average_token_count": float(sum(token_lengths) / len(token_lengths)) if token_lengths else 0.0,
        "median_token_count": float(pd.Series(token_lengths).median()) if token_lengths else 0.0,
        "vocabulary_size": int(len(token_frequencies)),
        "top_terms": token_frequencies.most_common(20),
        "candidate_domain_stopwords": candidate_domain_stopwords,
        "protected_terms": ["online", "learning", "education", "course", "student"],
        "use_bigrams": bool(use_bigrams),
        "use_trigrams": bool(use_trigrams),
    }

    output_columns = ["id", "text", "clean_text", "tokens_lda", "source", "date", "rating", "course", "platform", "language"]
    working = working[output_columns]
    return PreprocessingResult(dataframe=working, statistics=statistics)


def save_preprocessed_dataset(df: pd.DataFrame, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def save_preprocessing_statistics(statistics: dict[str, object], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for metric, value in statistics.items():
        rows.append({"metric": metric, "value": value})
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def preprocess_and_save(
    df: pd.DataFrame,
    output_dataset_path: str | Path,
    output_statistics_path: str | Path,
    domain_stopwords_path: str | Path | None = None,
    use_bigrams: bool = DEFAULT_BIGRAMS,
    use_trigrams: bool = DEFAULT_TRIGRAMS,
) -> PreprocessingResult:
    """Run the preprocessing pipeline and persist outputs."""

    result = preprocess_dataframe(
        df=df,
        domain_stopwords_path=domain_stopwords_path,
        use_bigrams=use_bigrams,
        use_trigrams=use_trigrams,
    )
    save_preprocessed_dataset(result.dataframe, output_dataset_path)
    save_preprocessing_statistics(result.statistics, output_statistics_path)
    return result
