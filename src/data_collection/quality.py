"""Dataset quality checks for integrated topic-modeling inputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .schema import REQUIRED_COLUMNS


@dataclass
class QualityReport:
    """Summary of dataset quality before and after filtering."""

    raw_records: int
    valid_records: int
    removed_records: int
    duplicate_records: int
    missing_values: dict[str, int]
    records_by_source: dict[str, int]
    records_by_year: dict[str, int]
    text_length_statistics: dict[str, float]
    missing_text_records: int
    empty_text_records: int
    duplicate_id_records: int
    duplicate_text_records: int
    invalid_date_records: int
    short_text_records: int
    suspicious_records: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_series(df: pd.DataFrame, column_name: str) -> pd.Series:
    if column_name not in df.columns:
        return pd.Series(dtype="object")
    return df[column_name]


def _string_series(df: pd.DataFrame, column_name: str) -> pd.Series:
    series = _safe_series(df, column_name)
    if series.empty:
        return series
    return series.fillna("").astype(str).str.strip()


def _count_missing_values(df: pd.DataFrame) -> dict[str, int]:
    return {column: int(df[column].isna().sum()) for column in df.columns}


def _distribution(series: pd.Series, missing_label: str = "<missing>") -> dict[str, int]:
    if series.empty:
        return {}
    normalized = series.fillna(missing_label).astype(str).str.strip()
    normalized = normalized.mask(normalized.eq(""), missing_label)
    return normalized.value_counts(dropna=False).sort_index().to_dict()


def _detect_suspicious_text(text: str) -> bool:
    if not text:
        return False
    lowered = text.lower()
    url_count = lowered.count("http://") + lowered.count("https://") + lowered.count("www.")
    repeated_chars = any(segment in lowered for segment in ("!!!!!", "?????", "$$$$$", "http://bit.ly"))
    too_many_mentions = lowered.count("@") >= 3
    all_caps_ratio = 0.0
    letters = [char for char in text if char.isalpha()]
    if letters:
        all_caps_ratio = sum(char.isupper() for char in letters) / len(letters)
    repeated_tokens = False
    tokens = lowered.split()
    if len(tokens) >= 8:
        token_counts = pd.Series(tokens).value_counts()
        repeated_tokens = bool((token_counts >= max(3, len(tokens) // 2)).any())
    return bool(url_count >= 2 or repeated_chars or too_many_mentions or all_caps_ratio > 0.8 or repeated_tokens)


def inspect_quality(df: pd.DataFrame, short_text_threshold: int = 20) -> tuple[pd.DataFrame, QualityReport]:
    """Annotate records with quality flags and build a report."""

    working = df.copy()
    if "text" not in working.columns:
        working["text"] = pd.NA
    if "id" not in working.columns:
        working["id"] = pd.NA
    if "date" not in working.columns:
        working["date"] = pd.NaT
    if "source" not in working.columns:
        working["source"] = pd.NA

    working["text_clean"] = working["text"].fillna("").astype(str).str.strip()
    working["text_length"] = working["text_clean"].str.len()
    working["parsed_date"] = pd.to_datetime(working["date"], errors="coerce", utc=False)
    working["year"] = working["parsed_date"].dt.year
    working["is_missing_text"] = working["text"].isna()
    working["is_empty_text"] = working["text_clean"].eq("")
    working["is_duplicate_id"] = working["id"].fillna("").astype(str).str.strip().duplicated(keep=False)
    working["is_duplicate_text"] = working["text_clean"].duplicated(keep=False) & working["text_clean"].ne("")
    working["is_invalid_date"] = working["parsed_date"].isna()
    working["is_short_text"] = working["text_length"].fillna(0).lt(short_text_threshold) & working["text_clean"].ne("")
    working["is_suspicious"] = working["text_clean"].map(_detect_suspicious_text)
    working["remove_reason"] = ""

    remove_mask = (
        working["is_missing_text"]
        | working["is_empty_text"]
        | working["is_duplicate_id"]
        | working["is_duplicate_text"]
        | working["is_invalid_date"]
        | working["is_short_text"]
        | working["is_suspicious"]
    )

    reason_columns = [
        ("missing_text", working["is_missing_text"]),
        ("empty_text", working["is_empty_text"]),
        ("duplicate_id", working["is_duplicate_id"]),
        ("duplicate_text", working["is_duplicate_text"]),
        ("invalid_date", working["is_invalid_date"]),
        ("short_text", working["is_short_text"]),
        ("suspicious", working["is_suspicious"]),
    ]
    for reason_name, condition in reason_columns:
        working.loc[condition, "remove_reason"] = working.loc[condition, "remove_reason"].mask(
            working.loc[condition, "remove_reason"].eq(""), reason_name
        )
        working.loc[condition & working["remove_reason"].ne(reason_name), "remove_reason"] = (
            working.loc[condition & working["remove_reason"].ne(reason_name), "remove_reason"]
            + ";"
            + reason_name
        )

    valid_records = working.loc[~remove_mask].copy()
    quality_report = QualityReport(
        raw_records=int(len(working)),
        valid_records=int(len(valid_records)),
        removed_records=int(remove_mask.sum()),
        duplicate_records=int(working["is_duplicate_id"].sum() + working["is_duplicate_text"].sum()),
        missing_values=_count_missing_values(working[list(working.columns.intersection(REQUIRED_COLUMNS))]),
        records_by_source=_distribution(_string_series(valid_records, "source")),
        records_by_year=_distribution(valid_records["year"].astype("Int64").astype(str).replace("<NA>", pd.NA))
        if not valid_records.empty
        else {},
        text_length_statistics={
            "mean": float(valid_records["text_length"].mean()) if not valid_records.empty else 0.0,
            "median": float(valid_records["text_length"].median()) if not valid_records.empty else 0.0,
            "min": float(valid_records["text_length"].min()) if not valid_records.empty else 0.0,
            "max": float(valid_records["text_length"].max()) if not valid_records.empty else 0.0,
        },
        missing_text_records=int(working["is_missing_text"].sum()),
        empty_text_records=int(working["is_empty_text"].sum()),
        duplicate_id_records=int(working["is_duplicate_id"].sum()),
        duplicate_text_records=int(working["is_duplicate_text"].sum()),
        invalid_date_records=int(working["is_invalid_date"].sum()),
        short_text_records=int(working["is_short_text"].sum()),
        suspicious_records=int(working["is_suspicious"].sum()),
    )
    return valid_records, quality_report


def save_quality_report(report: QualityReport, output_path: str | Path) -> Path:
    """Save the quality report as a flat CSV table."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    report_rows = [
        {"metric": "raw_records", "value": report.raw_records},
        {"metric": "valid_records", "value": report.valid_records},
        {"metric": "removed_records", "value": report.removed_records},
        {"metric": "duplicate_records", "value": report.duplicate_records},
        {"metric": "missing_text_records", "value": report.missing_text_records},
        {"metric": "empty_text_records", "value": report.empty_text_records},
        {"metric": "duplicate_id_records", "value": report.duplicate_id_records},
        {"metric": "duplicate_text_records", "value": report.duplicate_text_records},
        {"metric": "invalid_date_records", "value": report.invalid_date_records},
        {"metric": "short_text_records", "value": report.short_text_records},
        {"metric": "suspicious_records", "value": report.suspicious_records},
        {"metric": "records_by_source", "value": report.records_by_source},
        {"metric": "records_by_year", "value": report.records_by_year},
        {"metric": "text_length_statistics", "value": report.text_length_statistics},
        {"metric": "missing_values", "value": report.missing_values},
    ]
    pd.DataFrame(report_rows).to_csv(path, index=False)
    return path
