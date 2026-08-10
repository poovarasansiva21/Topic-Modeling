"""Phase 12 — Multi-Source Topic Comparison (standalone runner).

Outputs
-------
results/tables/source_topic_distribution.csv
results/tables/source_topic_sentiment.csv
results/tables/source_similarity.csv
results/figures/source_topic_distribution.png
results/figures/source_topic_heatmap.png
results/figures/source_similarity_heatmap.png
results/figures/source_sentiment_bar.png
results/figures/source_topic_network.png
results/reports/multi_source_analysis_report.md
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
from src.multi_source_analysis import (
    build_network_edges,
    compute_source_similarity,
    compute_source_topic_distribution,
    detect_source_column,
    placeholder_figure,
    plot_similarity_heatmap,
    plot_source_sentiment_bar,
    plot_source_topic_distribution,
    plot_source_topic_heatmap,
    plot_source_topic_network,
    single_source_note,
    summarise_source_profiles,
    write_multi_source_report,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_PATH      = PROCESSED_DATA_DIR / "preprocessed_dataset.csv"
DOC_TOPIC_PATH    = RESULTS_DIR / "tables" / "document_topic_table.csv"
TOPIC_LABELS_PATH = RESULTS_DIR / "tables" / "topic_labels.csv"
SRC_SENT_PATH     = RESULTS_DIR / "tables" / "source_topic_sentiment.csv"

TABLES_DIR  = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = RESULTS_DIR / "reports"

DIST_OUT     = TABLES_DIR  / "source_topic_distribution.csv"
SRC_SENT_OUT = TABLES_DIR  / "source_topic_sentiment.csv"
SIM_OUT      = TABLES_DIR  / "source_similarity.csv"
DIST_FIG     = FIGURES_DIR / "source_topic_distribution.png"
HEATMAP_FIG  = FIGURES_DIR / "source_topic_heatmap.png"
SIM_HEATMAP  = FIGURES_DIR / "source_similarity_heatmap.png"
SENT_BAR_FIG = FIGURES_DIR / "source_sentiment_bar.png"
NETWORK_FIG  = FIGURES_DIR / "source_topic_network.png"
REPORT_OUT   = REPORTS_DIR / "multi_source_analysis_report.md"

for d in [TABLES_DIR, FIGURES_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Header ────────────────────────────────────────────────────────────────────
print("=" * 60)
print("PHASE 12 -- MULTI-SOURCE TOPIC COMPARISON")
print("=" * 60)

# ── STEP 1: Load inputs ───────────────────────────────────────────────────────
print("\n--- Loading inputs ---")
dataset   = pd.read_csv(DATASET_PATH, dtype=str)
doc_topic = pd.read_csv(DOC_TOPIC_PATH)
labels_df = pd.read_csv(TOPIC_LABELS_PATH)

topic_labels: dict[int, str] = dict(
    zip(labels_df["topic_id"].astype(int), labels_df["final_label"].astype(str))
)
num_topics = len(topic_labels)

print(f"  Dataset size    : {len(dataset)} documents")
print(f"  Number of topics: {num_topics}")
print(f"  Topic labels    : {topic_labels}")

# ── STEP 2: Detect source column ──────────────────────────────────────────────
print("\n--- Detecting source column ---")
src_col = detect_source_column(doc_topic)
if src_col is None:
    src_col = detect_source_column(dataset)
    if src_col:
        id_col = "id" if "id" in dataset.columns else dataset.columns[0]
        doc_topic = doc_topic.merge(
            dataset[[id_col, src_col]].rename(columns={id_col: "document_id"}),
            on="document_id", how="left",
        )

if src_col is None:
    print("  WARNING: No source column found — all documents treated as one source.")
    doc_topic["source"] = "unknown"
    src_col = "source"

# Normalise to 'source'
if src_col != "source":
    doc_topic = doc_topic.rename(columns={src_col: "source"})

sources       = sorted(doc_topic["source"].dropna().unique().tolist())
single_source = len(sources) < 2
print(f"  Source column   : '{src_col}'")
print(f"  Sources found   : {sources}")
print(f"  Single source   : {single_source}")

# ── STEP 3: Topic distribution per source ────────────────────────────────────
print("\n--- Computing topic distribution by source ---")
dist_df = compute_source_topic_distribution(doc_topic, topic_labels, "source")
dist_df.to_csv(DIST_OUT, index=False)
print(f"  Saved: {DIST_OUT.name}")
print(dist_df.to_string(index=False))

# ── STEP 4: Source-topic sentiment ───────────────────────────────────────────
print("\n--- Loading source_topic_sentiment ---")
if SRC_SENT_PATH.exists():
    src_sent_df = pd.read_csv(SRC_SENT_PATH)
    print(f"  Loaded: {SRC_SENT_PATH.name}")
else:
    src_sent_df = pd.DataFrame(columns=[
        "source", "topic", "topic_label",
        "positive", "neutral", "negative", "average_sentiment",
    ])
    print("  WARNING: source_topic_sentiment.csv not found — empty table used.")

src_sent_df.to_csv(SRC_SENT_OUT, index=False)
print(f"  Saved: {SRC_SENT_OUT.name}")
print(src_sent_df.to_string(index=False))

# ── STEP 5: Pairwise similarity ───────────────────────────────────────────────
print("\n--- Computing pairwise source similarity ---")
if single_source:
    print(f"  NOTE: {single_source_note()}")
    sim_df = pd.DataFrame(columns=[
        "source_A", "source_B", "jaccard_similarity",
        "cosine_similarity", "shared_topics", "unique_topics",
    ])
else:
    sim_df = compute_source_similarity(dist_df, topic_labels)
    print(sim_df.to_string(index=False))

sim_df.to_csv(SIM_OUT, index=False)
print(f"  Saved: {SIM_OUT.name}")

# ── STEP 6: Source profiles ───────────────────────────────────────────────────
print("\n--- Building source profiles ---")
profiles = summarise_source_profiles(dist_df, src_sent_df, topic_labels)
for src, prof in profiles.items():
    print(f"  {src}: dominant=T{prof['dominant_topic_id']} "
          f"({prof['dominant_topic_label']}), "
          f"docs={prof['document_count']}, "
          f"avg_sentiment={prof['avg_sentiment']:.4f}")

# ── STEP 7: Figures ───────────────────────────────────────────────────────────
print("\n--- Generating figures ---")
_PH_MSG = "Multi-source comparison requires\ndatasets from multiple platforms."

plot_source_topic_distribution(dist_df, DIST_FIG)
print(f"  {DIST_FIG.name}")

plot_source_topic_heatmap(dist_df, HEATMAP_FIG)
print(f"  {HEATMAP_FIG.name}")

if single_source:
    placeholder_figure("Pairwise Source Similarity", _PH_MSG, SIM_HEATMAP)
    print(f"  {SIM_HEATMAP.name} (placeholder)")
else:
    plot_similarity_heatmap(sim_df, sources, SIM_HEATMAP)
    print(f"  {SIM_HEATMAP.name}")

if src_sent_df.empty:
    placeholder_figure("Sentiment by Source", "No sentiment data available.", SENT_BAR_FIG)
    print(f"  {SENT_BAR_FIG.name} (placeholder)")
else:
    plot_source_sentiment_bar(src_sent_df, SENT_BAR_FIG)
    print(f"  {SENT_BAR_FIG.name}")

nodes, edges = build_network_edges(dist_df, topic_labels)
plot_source_topic_network(nodes, edges, NETWORK_FIG)
print(f"  {NETWORK_FIG.name}")

# ── STEP 8: Report ────────────────────────────────────────────────────────────
print("\n--- Writing multi-source analysis report ---")
write_multi_source_report(
    REPORT_OUT,
    sources=sources,
    num_topics=num_topics,
    topic_labels=topic_labels,
    dist_df=dist_df,
    similarity_df=sim_df,
    profiles=profiles,
    single_source=single_source,
    timestamp=datetime.now(timezone.utc).isoformat(),
)
print(f"  {REPORT_OUT.name}")

# ── STEP 9: Validation ────────────────────────────────────────────────────────
print("\n--- Validation ---")
required_files = [
    DIST_OUT, SRC_SENT_OUT, SIM_OUT,
    DIST_FIG, HEATMAP_FIG, SIM_HEATMAP,
    SENT_BAR_FIG, NETWORK_FIG, REPORT_OUT,
]
all_ok = True
for fp in required_files:
    exists = fp.exists()
    print(f"  {'OK     ' if exists else 'MISSING'} : {fp.name}")
    if not exists:
        all_ok = False

checks = {
    "source_topic_distribution has rows": len(dist_df) > 0,
    "source_similarity has correct cols": all(
        c in sim_df.columns for c in
        ["source_A", "source_B", "jaccard_similarity", "cosine_similarity"]
    ),
    "all topic labels present": dist_df["topic_label"].notna().all(),
    "percentage sums ~100 per source": all(
        abs(grp["percentage"].sum() - 100.0) < 0.1
        for _, grp in dist_df.groupby("source")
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
print("PHASE 12 COMPLETED SUCCESSFULLY" if all_ok else "PHASE 12 INCOMPLETE -- fix failures above")
print("=" * 60)
print(f"Number of Sources    : {len(sources)}")
print(f"Number of Topics     : {num_topics}")
print(f"Datasets Compared    : {', '.join(sources)}")
print()
print("Generated Tables:")
for fp in [DIST_OUT, SRC_SENT_OUT, SIM_OUT]:
    print(f"  {fp.name}")
print()
print("Generated Figures:")
for fp in [DIST_FIG, HEATMAP_FIG, SIM_HEATMAP, SENT_BAR_FIG, NETWORK_FIG]:
    print(f"  {fp.name}")
print()
print(f"Report Location      : {REPORT_OUT}")
print(f"Notebook Location    : notebooks/14_multi_source_topic_comparison.ipynb")
print(f"Python Runner        : run_phase12.py")
print(f"Batch Runner         : run_phase12.bat")
print(f"Validation Status    : {'ALL PASS' if all_ok else 'FAILURES DETECTED'}")
