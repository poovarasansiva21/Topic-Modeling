"""Validation helpers for the Phase 1 ingestion pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .schema import REQUIRED_COLUMNS


@dataclass
class IngestionReport:
    """Summary of a CSV ingestion and validation run."""

    file_path: str
    record_count: int
    missing_columns: list[str]
    missing_text_count: int
    duplicate_id_count: int
    duplicate_text_count: int
    invalid_date_count: int
    source_distribution: dict[str, int]
    date_distribution: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_series(df: pd.DataFrame, column_name: str) -> pd.Series:
    if column_name not in df.columns:
        return pd.Series(dtype="object")
    return df[column_name]


def _string_distribution(series: pd.Series) -> dict[str, int]:
    if series.empty:
        return {}
    normalized = series.fillna("<missing>").astype(str).str.strip()
    normalized = normalized.mask(normalized.eq(""), "<missing>")
    return normalized.value_counts(dropna=False).sort_index().to_dict()


def validate_dataset(df: pd.DataFrame, file_path: str | Path = "<in-memory>") -> IngestionReport:
    """Validate a dataframe against the unified ingestion schema."""

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]

    text_series = _safe_series(df, "text")
    if text_series.empty:
        missing_text_count = len(df)
        duplicate_text_count = 0
    else:
        text_normalized = text_series.fillna("").astype(str).str.strip()
        missing_text_count = int(text_normalized.eq("").sum())
        duplicate_text_count = int(text_normalized.duplicated(keep=False).sum())

    id_series = _safe_series(df, "id")
    if id_series.empty:
        duplicate_id_count = 0
    else:
        id_normalized = id_series.fillna("").astype(str).str.strip()
        duplicate_id_count = int(id_normalized.duplicated(keep=False).sum())

    date_series = _safe_series(df, "date")
    if date_series.empty:
        invalid_date_count = len(df)
        date_distribution: dict[str, int] = {}
    else:
        parsed_dates = pd.to_datetime(date_series, errors="coerce", utc=False)
        invalid_date_count = int(parsed_dates.isna().sum())
        date_distribution = (
            parsed_dates.dropna()
            .dt.to_period("M")
            .astype(str)
            .value_counts()
            .sort_index()
            .to_dict()
        )

    source_distribution = _string_distribution(_safe_series(df, "source"))

    return IngestionReport(
        file_path=str(file_path),
        record_count=int(len(df)),
        missing_columns=missing_columns,
        missing_text_count=missing_text_count,
        duplicate_id_count=duplicate_id_count,
        duplicate_text_count=duplicate_text_count,
        invalid_date_count=invalid_date_count,
        source_distribution=source_distribution,
        date_distribution=date_distribution,
    )
