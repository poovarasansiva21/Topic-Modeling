"""Multi-source integration helpers for Phase 2 dataset quality processing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from .loader import load_csv_dataset
from .quality import QualityReport, inspect_quality, save_quality_report
from .schema import UNIFIED_COLUMNS


@dataclass
class IntegrationResult:
    """Container for the integrated dataframe and its quality report."""

    dataframe: pd.DataFrame
    report: QualityReport


def _normalize_source_dataframe(df: pd.DataFrame, source_name: str | None = None) -> pd.DataFrame:
    normalized = df.copy()
    for column_name in UNIFIED_COLUMNS:
        if column_name not in normalized.columns:
            normalized[column_name] = pd.NA
    if source_name and normalized["source"].isna().all():
        normalized["source"] = source_name
    return normalized


def load_source_dataset(source: str | Path | pd.DataFrame, source_name: str | None = None) -> pd.DataFrame:
    """Load a source dataset from CSV or accept an in-memory dataframe."""

    if isinstance(source, pd.DataFrame):
        return _normalize_source_dataframe(source, source_name=source_name)

    dataset = load_csv_dataset(source)
    inferred_name = source_name or Path(source).stem
    return _normalize_source_dataframe(dataset, source_name=inferred_name)


def integrate_source_datasets(
    sources: Iterable[str | Path | pd.DataFrame],
    source_names: Iterable[str | None] | None = None,
    short_text_threshold: int = 20,
    deduplicate_after_merge: bool = True,
) -> IntegrationResult:
    """Load multiple sources, combine them, and run quality checks."""

    source_list = list(sources)
    if not source_list:
        raise ValueError("At least one source dataset is required for integration.")

    name_list = list(source_names) if source_names is not None else [None] * len(source_list)
    if len(name_list) != len(source_list):
        raise ValueError("source_names must match the number of sources.")

    frames = [load_source_dataset(source, source_name=name) for source, name in zip(source_list, name_list)]
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = combined[sorted(combined.columns, key=lambda column: (column not in UNIFIED_COLUMNS, column))]

    valid_records, report = inspect_quality(combined, short_text_threshold=short_text_threshold)
    if deduplicate_after_merge and not valid_records.empty:
        valid_records = valid_records.drop_duplicates(subset=[column for column in ["id", "text"] if column in valid_records.columns])

    return IntegrationResult(dataframe=valid_records.reset_index(drop=True), report=report)


def save_integrated_dataset(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save the integrated dataset to a new interim file."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def integrate_and_save(
    sources: Iterable[str | Path | pd.DataFrame],
    output_dataset_path: str | Path,
    output_report_path: str | Path,
    source_names: Iterable[str | None] | None = None,
    short_text_threshold: int = 20,
) -> IntegrationResult:
    """Run integration, save outputs, and return the result."""

    result = integrate_source_datasets(
        sources=sources,
        source_names=source_names,
        short_text_threshold=short_text_threshold,
    )
    save_integrated_dataset(result.dataframe, output_dataset_path)
    save_quality_report(result.report, output_report_path)
    return result
