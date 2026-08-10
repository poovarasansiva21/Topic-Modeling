"""Reusable utilities for Phase 10 — Temporal Topic Evolution."""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── Date parsing ──────────────────────────────────────────────────────────────

_DATE_FORMATS = [
    "%Y-%m-%d",
    "%d-%m-%Y",
    "%Y/%m/%d",
    "%m/%d/%Y",
    "%Y-%m",
    "%Y",
]


def parse_dates(series: pd.Series) -> tuple[pd.Series, int, int]:
    """Try multiple date formats; return (parsed_series, n_valid, n_invalid).

    Parameters
    ----------
    series:
        Raw date column (string or mixed).

    Returns
    -------
    parsed : pd.Series[datetime64]
        NaT for unparseable entries.
    n_valid : int
    n_invalid : int
    """
    parsed = pd.to_datetime(series, errors="coerce")

    # For entries still NaT, try explicit formats
    mask_nat = parsed.isna()
    if mask_nat.any():
        for fmt in _DATE_FORMATS:
            still_nat = parsed.isna()
            if not still_nat.any():
                break
            parsed[still_nat] = pd.to_datetime(
                series[still_nat], format=fmt, errors="coerce"
            )

    n_valid = int(parsed.notna().sum())
    n_invalid = int(parsed.isna().sum())
    return parsed, n_valid, n_invalid


def detect_date_column(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    """Return the first candidate column name that exists in *df*, else None."""
    for col in candidates:
        if col in df.columns:
            return col
    return None


# ── Temporal aggregation ──────────────────────────────────────────────────────

def choose_granularity(dates: pd.Series) -> str:
    """Choose year/quarter/month/semester based on date range.

    Rules
    -----
    - < 3 months  → month
    - < 18 months → month
    - < 4 years   → quarter
    - else        → year
    """
    valid = dates.dropna()
    if valid.empty:
        return "month"
    span_days = (valid.max() - valid.min()).days
    if span_days < 548:   # < ~18 months
        return "month"
    elif span_days < 1461:  # < 4 years
        return "quarter"
    else:
        return "year"


def add_time_period(df: pd.DataFrame, date_col: str, granularity: str) -> pd.DataFrame:
    """Add a *time_period* string column to *df* based on *granularity*."""
    df = df.copy()
    dt = df[date_col]
    if granularity == "month":
        df["time_period"] = dt.dt.to_period("M").astype(str)
    elif granularity == "quarter":
        df["time_period"] = dt.dt.to_period("Q").astype(str)
    elif granularity == "semester":
        sem = dt.dt.month.apply(lambda m: "H1" if m <= 6 else "H2")
        df["time_period"] = dt.dt.year.astype(str) + "-" + sem
    else:  # year
        df["time_period"] = dt.dt.year.astype(str)
    return df


def aggregate_topic_evolution(
    doc_topic_df: pd.DataFrame,
    topic_labels: dict[int, str],
) -> pd.DataFrame:
    """Aggregate document counts per (time_period, topic_id).

    Parameters
    ----------
    doc_topic_df:
        Must contain columns: time_period, dominant_topic.
    topic_labels:
        Mapping topic_id → label string.

    Returns
    -------
    DataFrame with columns:
        time_period, topic_id, topic_label, document_count, relative_frequency
    """
    grp = (
        doc_topic_df.groupby(["time_period", "dominant_topic"])
        .size()
        .reset_index(name="document_count")
    )
    grp.rename(columns={"dominant_topic": "topic_id"}, inplace=True)

    # relative frequency within each time period
    period_totals = grp.groupby("time_period")["document_count"].transform("sum")
    grp["relative_frequency"] = grp["document_count"] / period_totals

    grp["topic_label"] = grp["topic_id"].map(topic_labels).fillna(
        grp["topic_id"].apply(lambda x: f"Topic {x}")
    )

    col_order = ["time_period", "topic_id", "topic_label", "document_count", "relative_frequency"]
    return grp[col_order].sort_values(["time_period", "topic_id"]).reset_index(drop=True)


# ── Placeholder helpers ───────────────────────────────────────────────────────

def make_placeholder_evolution(num_topics: int) -> pd.DataFrame:
    """Return a single-row placeholder DataFrame when no timestamps exist."""
    return pd.DataFrame([{
        "time_period": "N/A",
        "topic_id": i,
        "topic_label": f"Topic {i}",
        "document_count": 0,
        "relative_frequency": 0.0,
    } for i in range(num_topics)])


def make_placeholder_doc_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return document_topic_table with NaT dates when no date column exists."""
    return pd.DataFrame({
        "document_id": df.index,
        "dominant_topic": pd.NA,
        "topic_probability": pd.NA,
        "date": pd.NaT,
        "source": df.get("source", pd.Series(["unknown"] * len(df))),
    })
