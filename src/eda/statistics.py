"""EDA statistics for the processed topic-modeling dataset."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from collections import Counter
from typing import Any

import pandas as pd


@dataclass
class EDAResult:
    """Container for EDA outputs."""

    summary: dict[str, Any]
    tables: dict[str, pd.DataFrame]

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "tables": {name: table.to_dict(orient="records") for name, table in self.tables.items()},
        }


def _safe_datetime_series(df: pd.DataFrame, column_name: str = "date") -> pd.Series:
    if column_name not in df.columns:
        return pd.Series(dtype="datetime64[ns]")
    return pd.to_datetime(df[column_name], errors="coerce", utc=False)


def _split_tokens(tokens_text: str) -> list[str]:
    if not isinstance(tokens_text, str) or not tokens_text.strip():
        return []
    return [token.strip() for token in tokens_text.split() if token.strip()]


def _token_counts(df: pd.DataFrame) -> Counter:
    counter: Counter = Counter()
    if "tokens_lda" not in df.columns:
        return counter
    for tokens_text in df["tokens_lda"].fillna("").astype(str).tolist():
        counter.update(_split_tokens(tokens_text))
    return counter


def _count_ngrams(token_counter: Counter, ngram_size: int) -> pd.DataFrame:
    rows = []
    for token, frequency in token_counter.items():
        if token.count("_") + 1 == ngram_size:
            rows.append({"term": token.replace("_", " "), "frequency": int(frequency)})
    if not rows:
        return pd.DataFrame(columns=["term", "frequency"])
    return pd.DataFrame(rows).sort_values(["frequency", "term"], ascending=[False, True]).reset_index(drop=True)


def _count_unigrams(token_counter: Counter) -> pd.DataFrame:
    rows = []
    for token, frequency in token_counter.items():
        if "_" not in token:
            rows.append({"term": token, "frequency": int(frequency)})
    if not rows:
        return pd.DataFrame(columns=["term", "frequency"])
    return pd.DataFrame(rows).sort_values(["frequency", "term"], ascending=[False, True]).reset_index(drop=True)


def _time_distribution(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    if "date" not in df.columns:
        return pd.DataFrame(columns=[freq, "documents"])
    parsed_dates = _safe_datetime_series(df, "date")
    valid_dates = parsed_dates.dropna()
    if valid_dates.empty:
        return pd.DataFrame(columns=[freq, "documents"])
    periods = valid_dates.dt.to_period(freq)
    return periods.value_counts().sort_index().rename_axis(freq).reset_index(name="documents")


def compute_eda_statistics(df: pd.DataFrame) -> EDAResult:
    """Compute the required EDA statistics and tabular summaries."""

    working = df.copy()
    working["parsed_date"] = _safe_datetime_series(working, "date")
    working["year"] = working["parsed_date"].dt.year
    working["month"] = working["parsed_date"].dt.to_period("M").astype(str)
    working["text_length"] = working["text"].fillna("").astype(str).str.len()

    token_counter = _token_counts(working)
    unigram_table = _count_unigrams(token_counter)
    bigram_table = _count_ngrams(token_counter, 2)
    trigram_table = _count_ngrams(token_counter, 3)

    summary: dict[str, Any] = {
        "total_documents": int(len(working)),
        "documents_by_source": working["source"].fillna("<missing>").astype(str).value_counts().sort_index().to_dict() if "source" in working.columns else {},
        "documents_by_year": working.dropna(subset=["year"])["year"].astype(int).value_counts().sort_index().to_dict() if "year" in working.columns else {},
        "documents_by_month": working.dropna(subset=["month"])["month"].astype(str).value_counts().sort_index().to_dict() if "month" in working.columns else {},
        "vocabulary_size": int(len({token for token in token_counter if "_" not in token})),
        "average_text_length": float(working["text_length"].mean()) if len(working) else 0.0,
        "median_text_length": float(working["text_length"].median()) if len(working) else 0.0,
        "has_rating": bool("rating" in working.columns and working["rating"].notna().any()),
        "rating_distribution": working["rating"].dropna().value_counts().sort_index().to_dict() if "rating" in working.columns else {},
    }

    tables = {
        "text_lengths": pd.DataFrame(
            [
                {"id": row["id"], "source": row.get("source"), "date": row.get("date"), "text_length": int(row["text_length"]) }
                for _, row in working[["id", "source", "date", "text_length"]].iterrows()
            ]
        ),
        "documents_by_source": pd.DataFrame(
            [{"source": key, "documents": value} for key, value in summary["documents_by_source"].items()]
        ),
        "documents_by_year": pd.DataFrame(
            [{"year": key, "documents": value} for key, value in summary["documents_by_year"].items()]
        ),
        "documents_by_month": pd.DataFrame(
            [{"month": key, "documents": value} for key, value in summary["documents_by_month"].items()]
        ),
        "top_unigrams": unigram_table.head(20),
        "top_bigrams": bigram_table.head(20),
        "top_trigrams": trigram_table.head(20),
        "rating_distribution": pd.DataFrame(
            [{"rating": key, "documents": value} for key, value in summary["rating_distribution"].items()]
        ),
        "text_length_summary": pd.DataFrame(
            [
                {"metric": "average_text_length", "value": summary["average_text_length"]},
                {"metric": "median_text_length", "value": summary["median_text_length"]},
                {"metric": "vocabulary_size", "value": summary["vocabulary_size"]},
                {"metric": "total_documents", "value": summary["total_documents"]},
            ]
        ),
    }

    return EDAResult(summary=summary, tables=tables)


def save_eda_tables(tables: dict[str, pd.DataFrame], output_dir: str | Path) -> dict[str, Path]:
    """Save EDA tables to CSV files in the given directory."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    saved_paths: dict[str, Path] = {}
    for table_name, table in tables.items():
        file_path = output_path / f"{table_name}.csv"
        table.to_csv(file_path, index=False)
        saved_paths[table_name] = file_path
    return saved_paths
