"""Phase 11 — Sentiment-Aware Topic Analysis (standalone runner).

Outputs
-------
results/tables/document_sentiment.csv
results/tables/topic_sentiment.csv
results/tables/source_topic_sentiment.csv   (if source column exists)
results/figures/topic_sentiment_bar.png
results/figures/topic_sentiment_heatmap.png
results/figures/topic_sentiment_pie.png
results/figures/topic_sentiment_distribution.png
results/figures/sentiment_by_source.png     (if source column exists)
results/reports/sentiment_analysis_report.md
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

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from src.sentiment_analysis import (
    aggregate_by_source,
    aggregate_by_topic,
    build_document_sentiment,
    load_inputs,
    load_sentiment_model,
    plot_sentiment_bar,
    plot_sentiment_by_source,
    plot_sentiment_distribution,
    plot_sentiment_heatmap,
    plot_sentiment_pie,
    write_sentiment_report,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_PATH      = PROCESSED_DATA_DIR / "preprocessed_dataset.csv"
DOC_TOPIC_PATH    = RESULTS_DIR / "tables" / "document_topic_table.csv"
TOPIC_LABELS_PATH = RESULTS_DIR / "tables" / "topic_labels.csv"

TABLES_DIR  = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = RESULTS_DIR / "reports"

DOC_SENT_OUT    = TABLES_DIR  / "document_sentiment.csv"
TOPIC_SENT_OUT  = TABLES_DIR  / "topic_sentiment.csv"
SRC_SENT_OUT    = TABLES_DIR  / "source_topic_sentiment.csv"
BAR_OUT         = FIGURES_DIR / "topic_sentiment_bar.png"
HEATMAP_OUT     = FIGURES_DIR / "topic_sentiment_heatmap.png"
PIE_OUT         = FIGURES_DIR / "topic_sentiment_pie.png"
DIST_OUT        = FIGURES_DIR / "topic_sentiment_distribution.png"
SRC_FIG_OUT     = FIGURES_DIR / "sentiment_by_source.png"
REPORT_OUT      = REPORTS_DIR / "sentiment_analysis_report.md"

for d in [TABLES_DIR, FIGURES_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

TEXT_COL = "text"

# ── Header ────────────────────────────────────────────────────────────────────
print("=" * 60)
print("PHASE 11 -- SENTIMENT-AWARE TOPIC ANALYSIS")
print("=" * 60)

# ── STEP 1: Load sentiment model ──────────────────────────────────────────────
print("\n--- Loading sentiment model ---")
analyzer, model_name = load_sentiment_model()
print(f"  Sentiment model : {model_name}")

# ── STEP 2: Load inputs ───────────────────────────────────────────────────────
print("\n--- Loading inputs ---")
merged, topic_labels = load_inputs(DATASET_PATH, DOC_TOPIC_PATH, TOPIC_LABELS_PATH, TEXT_COL)
num_topics = len(topic_labels)
print(f"  Dataset size    : {len(merged)} documents")
print(f"  Number of topics: {num_topics}")
print(f"  Text column     : '{TEXT_COL}'")
print(f"  Topic labels    : {topic_labels}")

# ── STEP 3: Score documents ───────────────────────────────────────────────────
print("\n--- Scoring documents ---")
doc_sentiment = build_document_sentiment(merged, analyzer, TEXT_COL, topic_labels)
doc_sentiment.to_csv(DOC_SENT_OUT, index=False)
print(f"  Saved: {DOC_SENT_OUT}")
print(doc_sentiment[["document_id", "dominant_topic", "topic_label",
                      "sentiment", "compound_score"]].to_string(index=False))

# ── STEP 4: Topic-level aggregation ──────────────────────────────────────────
print("\n--- Aggregating by topic ---")
topic_sentiment = aggregate_by_topic(doc_sentiment, topic_labels)
topic_sentiment.to_csv(TOPIC_SENT_OUT, index=False)
print(f"  Saved: {TOPIC_SENT_OUT}")
print(topic_sentiment.to_string(index=False))

# ── STEP 5: Source-level aggregation ─────────────────────────────────────────
print("\n--- Aggregating by source ---")
source_sentiment = aggregate_by_source(doc_sentiment, topic_labels)
source_available = source_sentiment is not None and len(source_sentiment) > 0
if source_available:
    source_sentiment.to_csv(SRC_SENT_OUT, index=False)
    print(f"  Saved: {SRC_SENT_OUT}")
    print(source_sentiment.to_string(index=False))
else:
    print("  WARNING: Source column unavailable — skipping source_topic_sentiment.csv")

# ── STEP 6: Figures ───────────────────────────────────────────────────────────
print("\n--- Generating figures ---")

plot_sentiment_bar(topic_sentiment, BAR_OUT)
print(f"  {BAR_OUT.name}")

plot_sentiment_heatmap(topic_sentiment, HEATMAP_OUT)
print(f"  {HEATMAP_OUT.name}")

plot_sentiment_pie(doc_sentiment, PIE_OUT)
print(f"  {PIE_OUT.name}")

plot_sentiment_distribution(doc_sentiment, DIST_OUT)
print(f"  {DIST_OUT.name}")

if source_available:
    plot_sentiment_by_source(source_sentiment, SRC_FIG_OUT)
    print(f"  {SRC_FIG_OUT.name}")
else:
    print("  Skipping sentiment_by_source.png (no source data)")

# ── STEP 7: Report ────────────────────────────────────────────────────────────
print("\n--- Writing sentiment analysis report ---")
write_sentiment_report(
    REPORT_OUT,
    model_name=model_name,
    dataset_size=len(merged),
    topic_labels=topic_labels,
    doc_sentiment=doc_sentiment,
    topic_sentiment=topic_sentiment,
    source_available=source_available,
    timestamp=datetime.now(timezone.utc).isoformat(),
)
print(f"  {REPORT_OUT}")

# ── STEP 8: Validation ────────────────────────────────────────────────────────
print("\n--- Validation ---")
required_files = [
    DOC_SENT_OUT,
    TOPIC_SENT_OUT,
    BAR_OUT,
    HEATMAP_OUT,
    PIE_OUT,
    DIST_OUT,
    REPORT_OUT,
]
optional_files = [SRC_SENT_OUT, SRC_FIG_OUT] if source_available else []

all_ok = True
for fp in required_files:
    exists = fp.exists()
    print(f"  {'OK     ' if exists else 'MISSING'} : {fp.name}")
    if not exists:
        all_ok = False

for fp in optional_files:
    exists = fp.exists()
    print(f"  {'OK     ' if exists else 'MISSING'} : {fp.name} (optional)")

# Content checks
n_pos = int((doc_sentiment["sentiment"] == "positive").sum())
n_neu = int((doc_sentiment["sentiment"] == "neutral").sum())
n_neg = int((doc_sentiment["sentiment"] == "negative").sum())
avg_compound = float(doc_sentiment["compound_score"].mean())

checks = {
    "no NaN compound scores"    : not doc_sentiment["compound_score"].isna().any(),
    "no empty sentiment labels" : doc_sentiment["sentiment"].str.strip().ne("").all(),
    "topic_sentiment has rows"  : len(topic_sentiment) > 0,
    "all topics covered"        : set(topic_sentiment["topic_id"].tolist()) == set(
        doc_sentiment["dominant_topic"].dropna().astype(int).unique().tolist()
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
print("PHASE 11 COMPLETED" if all_ok else "PHASE 11 INCOMPLETE -- fix failures above")
print("=" * 60)
print(f"Dataset Size         : {len(merged)} documents")
print(f"Sentiment Model Used : {model_name}")
print(f"Number of Topics     : {num_topics}")
print(f"Positive Documents   : {n_pos}")
print(f"Neutral Documents    : {n_neu}")
print(f"Negative Documents   : {n_neg}")
print(f"Average Compound     : {avg_compound:.4f}")
print()
print("Generated Tables:")
for fp in [DOC_SENT_OUT, TOPIC_SENT_OUT] + (optional_files[:1] if source_available else []):
    print(f"  {fp.name}")
print()
print("Generated Figures:")
figs = [BAR_OUT, HEATMAP_OUT, PIE_OUT, DIST_OUT]
if source_available:
    figs.append(SRC_FIG_OUT)
for fp in figs:
    print(f"  {fp.name}")
print()
print(f"Report Location      : {REPORT_OUT}")
print(f"Notebook Location    : notebooks/13_sentiment_topic_analysis.ipynb")
print(f"Runner Script        : run_phase11.py")
print(f"Batch Script         : run_phase11.bat")
