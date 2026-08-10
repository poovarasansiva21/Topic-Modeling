"""CSV loader for the unified topic-modeling dataset schema."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .schema import UNIFIED_COLUMNS, build_unified_column_order, normalize_column_names
from .validator import IngestionReport, validate_dataset


@dataclass
class IngestionResult:
    """Container for the loaded dataframe and its validation report."""

    dataframe: pd.DataFrame
    report: IngestionReport


def _ensure_unified_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    for column_name in UNIFIED_COLUMNS:
        if column_name not in normalized.columns:
            normalized[column_name] = pd.NA
    return normalized[build_unified_column_order(normalized.columns)]


def load_csv_dataset(file_path: str | Path, encoding: str = "utf-8-sig") -> pd.DataFrame:
    """Load a CSV file and normalize its column names."""

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    dataframe = pd.read_csv(path, encoding=encoding)
    dataframe.columns = normalize_column_names(list(dataframe.columns))
    dataframe = _ensure_unified_columns(dataframe)
    return dataframe


def load_and_validate_csv(file_path: str | Path, encoding: str = "utf-8-sig") -> IngestionResult:
    """Load a CSV file, normalize it, and return a validation report."""

    dataframe = load_csv_dataset(file_path, encoding=encoding)
    report = validate_dataset(dataframe, file_path=file_path)
    return IngestionResult(dataframe=dataframe, report=report)
