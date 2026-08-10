"""Unified dataset schema and column-normalization helpers."""

from __future__ import annotations

from dataclasses import dataclass

REQUIRED_COLUMNS = ("id", "text", "source", "date")
OPTIONAL_COLUMNS = ("rating", "course", "platform", "language")
UNIFIED_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

COLUMN_ALIASES = {
    "document_id": "id",
    "doc_id": "id",
    "post_id": "id",
    "content": "text",
    "body": "text",
    "review_text": "text",
    "comment_text": "text",
    "created_at": "date",
    "timestamp": "date",
    "published_at": "date",
    "review_date": "date",
    "platform_name": "platform",
    "language_code": "language",
}


@dataclass(frozen=True)
class UnifiedSchemaInfo:
    """Metadata describing the unified ingestion schema."""

    required_columns: tuple[str, ...] = REQUIRED_COLUMNS
    optional_columns: tuple[str, ...] = OPTIONAL_COLUMNS
    unified_columns: tuple[str, ...] = UNIFIED_COLUMNS


def normalize_column_name(column_name: str) -> str:
    """Convert a source column name to a canonical snake_case form."""

    normalized = column_name.strip().lower().replace(" ", "_")
    return COLUMN_ALIASES.get(normalized, normalized)


def normalize_column_names(columns: list[str] | tuple[str, ...]) -> list[str]:
    """Normalize a collection of column names."""

    return [normalize_column_name(column_name) for column_name in columns]


def build_unified_column_order(existing_columns: list[str] | tuple[str, ...]) -> list[str]:
    """Return the preferred unified column order for a dataframe."""

    ordered_columns = [column for column in UNIFIED_COLUMNS if column in existing_columns]
    extra_columns = [column for column in existing_columns if column not in UNIFIED_COLUMNS]
    return ordered_columns + extra_columns
