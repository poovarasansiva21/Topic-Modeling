"""Phase 10 — Temporal Topic Evolution (standalone runner).

Outputs
-------
results/tables/document_topic_table.csv
results/tables/topic_evolution.csv
results/figures/topic_trend_line.png
results/figures/topic_heatmap.png
results/figures/topic_area_chart.png
results/figures/topic_frequency_bar.png
results/reports/temporal_analysis_report.md
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("matplotlib").setLevel(logging.WARNING)

import pandas as pd

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from src.temporal_analysis import (
    add_time_period,
    aggregate_topic_evolution,
    build_document_topic_table,
    choose_granularity,
    detect_date_column,
    load_inputs,
    make_placeholder_doc_table,
    make_placeholder_evolution,
    parse_dates,
    plot_area_chart,
    plot_frequency_bar,
    plot_heatmap,
    plot_trend_line,
    write_temporal_report,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_PATH      = PROCESSED_DATA_DIR / "preprocessed_dataset.csv"
DOC_TOPIC_PATH    = RESULTS_DIR / "tables" / "lda" / "document_topic_distribution.csv"
TOPIC_LABELS_PATH = RESULTS_DIR / "tables" / "topic_labels.csv"

TABLES_DIR  = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = RESULTS_DIR / "reports"

DOC_TOPIC_OUT  = TABLES_DIR / "document_topic_table.csv"
EVOLUTION_OUT  = TABLES_DIR / "topic_evolution.csv"
TREND_LINE_OUT = FIGURES_DIR / "topic_trend_line.png"
HEATMAP_OUT    = FIGURES_DIR / "topic_heatmap.png"
AREA_OUT       = FIGURES_DIR / "topic_area_chart.png"
BAR_OUT        = FIGURES_DIR / "topic_frequency_bar.png"
REPORT_OUT     = REPORTS_DIR / "temporal_analysis_report.md"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

_DATE_CANDIDATES = [
    "date", "created_at", "timestamp", "year", "month",
    "review_date", "published", "upload_date",
]

# ── Header ────────────────────────────────────────────────────────────────────
print("=" * 60)
print("PHASE 10 — TEMPORAL TOPIC EVOLUTION")
print("=" * 60)

# ── STEP 1: Load inputs ───────────────────────────────────────────────────────
print("\n--- Loading inputs ---")
dataset, doc_topic, topic_labels = load_inputs(DATASET_PATH, DOC_TOPIC_PATH, TOPIC_LABELS_PATH)
num_topics = len(topic_labels)
print(f"  Dataset size   : {len(dataset)} documents")
print(f"  Number of topics: {num_topics}")
print(f"  Topic labels   : {topic_labels}")

# ── STEP 2: Detect and parse date column ──────────────────────────────────────
print("\n--- Detecting timestamp column ---")
date_col = detect_date_column(dataset, _DATE_CANDIDATES)

is_placeholder = False
parsed_dates   = None
n_valid        = 0
n_invalid      = len(dataset)
granularity    = "month"
time_range     = "N/A"

if date_col:
    print(f"  Date column detected: '{date_col}'")
    parsed_dates, n_valid, n_invalid = parse_dates(dataset[date_col])
    print(f"  Valid timestamps  : {n_valid}")
    print(f"  Invalid timestamps: {n_invalid}")

    if n_valid == 0:
        print("  WARNING: No valid timestamps found — generating placeholder outputs.")
        is_placeholder = True
    else:
        valid_dates = parsed_dates.dropna()
        time_range  = f"{valid_dates.min().date()} to {valid_dates.max().date()}"
        granularity = choose_granularity(parsed_dates)
        print(f"  Time range        : {time_range}")
        print(f"  Granularity chosen: {granularity}")
else:
    print("  WARNING: No date column found — generating placeholder outputs.")
    print("  Temporal analysis requires datasets containing timestamps.")
    is_placeholder = True

# ── STEP 3: Build document_topic_table ───────────────────────────────────────
print("\n--- Building document_topic_table ---")
if is_placeholder:
    doc_topic_table = make_placeholder_doc_table(dataset)
else:
    doc_topic_table = build_document_topic_table(
        dataset, doc_topic, date_col, parsed_dates
    )
doc_topic_table.to_csv(DOC_TOPIC_OUT, index=False)
print(f"  Saved: {DOC_TOPIC_OUT}")
print(doc_topic_table.to_string(index=False))

# ── STEP 4: Temporal aggregation ──────────────────────────────────────────────
print("\n--- Aggregating topic evolution ---")
if is_placeholder:
    evo_df = make_placeholder_evolution(num_topics)
else:
    # Add time_period to doc_topic_table (only rows with valid dates)
    valid_mask = doc_topic_table["date"].notna()
    working_df = doc_topic_table[valid_mask].copy()
    working_df = add_time_period(working_df, "date", granularity)
    evo_df = aggregate_topic_evolution(working_df, topic_labels)

evo_df.to_csv(EVOLUTION_OUT, index=False)
print(f"  Saved: {EVOLUTION_OUT}")
print(evo_df.to_string(index=False))

# ── STEP 5: Figures ───────────────────────────────────────────────────────────
print("\n--- Generating figures ---")

if is_placeholder or evo_df["time_period"].eq("N/A").all():
    # Generate informative placeholder figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _placeholder_fig(title: str, path: Path) -> None:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(
            0.5, 0.5,
            "Temporal analysis requires\ndatasets containing timestamps.",
            ha="center", va="center", fontsize=14, color="gray",
            transform=ax.transAxes,
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()

    _placeholder_fig("Topic Trend Over Time", TREND_LINE_OUT)
    _placeholder_fig("Topic Frequency Heatmap", HEATMAP_OUT)
    _placeholder_fig("Topic Composition Over Time", AREA_OUT)
    _placeholder_fig("Document Count per Topic", BAR_OUT)
    print("  Placeholder figures generated (no timestamp data).")
else:
    plot_trend_line(evo_df, topic_labels, TREND_LINE_OUT)
    plot_heatmap(evo_df, topic_labels, HEATMAP_OUT)
    plot_area_chart(evo_df, topic_labels, AREA_OUT)
    plot_frequency_bar(evo_df, topic_labels, BAR_OUT)

for p in [TREND_LINE_OUT, HEATMAP_OUT, AREA_OUT, BAR_OUT]:
    print(f"  {p}")

# ── STEP 6: Report ────────────────────────────────────────────────────────────
print("\n--- Writing temporal analysis report ---")
write_temporal_report(
    REPORT_OUT,
    dataset_size=len(dataset),
    date_col=date_col,
    n_valid=n_valid,
    n_invalid=n_invalid,
    time_range=time_range,
    granularity=granularity,
    num_topics=num_topics,
    topic_labels=topic_labels,
    evo_df=evo_df,
    is_placeholder=is_placeholder,
    timestamp=datetime.now(timezone.utc).isoformat(),
)
print(f"  {REPORT_OUT}")

# ── STEP 7: Validation ────────────────────────────────────────────────────────
print("\n--- Validation ---")
expected_files = [
    DOC_TOPIC_OUT,
    EVOLUTION_OUT,
    TREND_LINE_OUT,
    HEATMAP_OUT,
    AREA_OUT,
    BAR_OUT,
    REPORT_OUT,
]
all_ok = True
for fp in expected_files:
    exists = fp.exists()
    status = "OK     " if exists else "MISSING"
    print(f"  {status} : {fp.name}")
    if not exists:
        all_ok = False

# Content checks
checks: dict[str, bool] = {
    "document_topic_table has rows"  : len(doc_topic_table) > 0,
    "topic_evolution has rows"       : len(evo_df) > 0,
    "topic_evolution has all columns": all(
        c in evo_df.columns
        for c in ["time_period", "topic_id", "topic_label", "document_count", "relative_frequency"]
    ),
}
print()
for check, result in checks.items():
    print(f"  {'PASS' if result else 'FAIL'} : {check}")
    if not result:
        all_ok = False

# ── Final summary ─────────────────────────────────────────────────────────────
print()
print("=" * 60)
if all_ok:
    print("PHASE 10 COMPLETED")
else:
    print("PHASE 10 INCOMPLETE — fix failures above")
print("=" * 60)
print(f"Dataset Size         : {len(dataset)} documents")
print(f"Timestamp Column     : {date_col or 'NOT FOUND'}")
print(f"Time Range           : {time_range}")
print(f"Number of Topics     : {num_topics}")
print(f"Granularity          : {granularity}")
print()
print("Generated Figures:")
for p in [TREND_LINE_OUT, HEATMAP_OUT, AREA_OUT, BAR_OUT]:
    print(f"  {p.name}")
print()
print("Generated Tables:")
print(f"  {DOC_TOPIC_OUT.name}")
print(f"  {EVOLUTION_OUT.name}")
print()
print(f"Report Location      : {REPORT_OUT}")
print(f"Notebook Location    : notebooks/12_temporal_topic_evolution.ipynb")
print(f"Runner Script        : run_phase10.py")
print(f"Batch Script         : run_phase10.bat")

if is_placeholder:
    print()
    print("⚠  PLACEHOLDER OUTPUTS GENERATED.")
    print("   A real timestamped dataset is required for")
    print("   publication-quality temporal analysis.")
