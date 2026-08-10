"""Phase 9 — Semantic Topic Labeling (standalone runner).

Outputs
-------
results/tables/topic_labels.csv
results/reports/semantic_validation_report.md
results/figures/topic_label_similarity_heatmap.png
results/figures/topic_label_confidence.png
"""

from __future__ import annotations

import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

# ── project root ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import RESULTS_DIR, RANDOM_STATE
from src.topic_labeling import (
    LabelingConfig, SemanticLabeler,
    build_topic_phrase, load_topic_terms,
    merge_manual_labels, save_topic_labels,
)

# ── paths ─────────────────────────────────────────────────────────────────────
LDA_TOPICS_PATH    = RESULTS_DIR / "tables" / "lda_topics.csv"
MANUAL_LABELS_PATH = RESULTS_DIR / "tables" / "manual_topic_labels.csv"
OUTPUT_LABELS_PATH = RESULTS_DIR / "tables" / "topic_labels.csv"
REPORTS_DIR        = RESULTS_DIR / "reports"
FIGURES_DIR        = RESULTS_DIR / "figures"
REPORT_PATH        = REPORTS_DIR / "semantic_validation_report.md"
HEATMAP_PATH       = FIGURES_DIR / "topic_label_similarity_heatmap.png"
CONFIDENCE_PATH    = FIGURES_DIR / "topic_label_confidence.png"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

TOP_WORDS = 10

# ── STEP 1: load topic terms ──────────────────────────────────────────────────
print("=" * 60)
print("PHASE 9 — SEMANTIC TOPIC LABELING")
print("=" * 60)

topic_terms = load_topic_terms(LDA_TOPICS_PATH, top_n=TOP_WORDS)
num_topics  = topic_terms["topic_id"].nunique()
num_words   = len(topic_terms)

print(f"LDA topics file  : {LDA_TOPICS_PATH}")
print(f"Number of topics : {num_topics}")
print(f"Words loaded     : {num_words}")

# ── STEP 2: build topic phrases ───────────────────────────────────────────────
print("\n--- Building topic phrases ---")
topic_phrases: dict[int, str] = {}
for tid in sorted(topic_terms["topic_id"].unique()):
    phrase = build_topic_phrase(topic_terms, int(tid), top_n=TOP_WORDS)
    topic_phrases[int(tid)] = phrase
    print(f"  Topic {tid}: {phrase}")

# ── STEP 3: load sentence-transformer model ───────────────────────────────────
print("\n--- Loading embedding model ---")
config  = LabelingConfig(top_words=TOP_WORDS, random_state=RANDOM_STATE)
labeler = SemanticLabeler(config)
model_name = labeler.load_model()
print(f"Embedding model  : {model_name}")

# ── STEP 4: generate labels ───────────────────────────────────────────────────
print("\n--- Generating automatic labels ---")
label_results = labeler.label_topics(topic_phrases)
for r in label_results:
    print(f"  Topic {r.topic_id}: '{r.automatic_label}'  (confidence={r.confidence_score:.4f})")

# ── STEP 5: merge manual labels ───────────────────────────────────────────────
print("\n--- Merging manual labels ---")
topic_labels_df = merge_manual_labels(label_results, MANUAL_LABELS_PATH)
print(topic_labels_df[["topic_id", "automatic_label", "manual_label",
                         "final_label", "confidence_score"]].to_string(index=False))

# ── STEP 6: save topic_labels.csv ─────────────────────────────────────────────
print("\n--- Saving topic_labels.csv ---")
save_topic_labels(topic_labels_df, OUTPUT_LABELS_PATH)
print(f"  {OUTPUT_LABELS_PATH}")

# ── STEP 7: figures ───────────────────────────────────────────────────────────
print("\n--- Generating figures ---")

# 7a: similarity heatmap (topics × candidate labels)
all_scores_matrix = np.array([
    [r.all_scores[lbl] for lbl in config.candidate_labels]
    for r in label_results
])  # shape: (num_topics, num_candidates)

fig, ax = plt.subplots(figsize=(14, max(4, num_topics * 0.8)))
im = ax.imshow(all_scores_matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
ax.set_xticks(range(len(config.candidate_labels)))
ax.set_xticklabels(config.candidate_labels, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(num_topics))
ax.set_yticklabels([f"Topic {r.topic_id}" for r in label_results], fontsize=9)
ax.set_title("Topic–Label Cosine Similarity Heatmap", fontsize=12, fontweight="bold")
ax.set_xlabel("Candidate Labels", fontsize=10)
ax.set_ylabel("LDA Topics", fontsize=10)
plt.colorbar(im, ax=ax, label="Cosine Similarity")
# annotate cells
for i in range(num_topics):
    for j in range(len(config.candidate_labels)):
        ax.text(j, i, f"{all_scores_matrix[i, j]:.2f}",
                ha="center", va="center", fontsize=6,
                color="black" if all_scores_matrix[i, j] < 0.7 else "white")
plt.tight_layout()
plt.savefig(HEATMAP_PATH, dpi=300, bbox_inches="tight")
plt.close()
print(f"  {HEATMAP_PATH}")

# 7b: confidence bar chart
fig, ax = plt.subplots(figsize=(8, max(3, num_topics * 0.7)))
topic_ids    = [r.topic_id for r in label_results]
confidences  = [r.confidence_score for r in label_results]
final_labels = topic_labels_df["final_label"].tolist()
colors = ["#2196F3" if c >= 0.4 else "#FF9800" if c >= 0.25 else "#F44336"
          for c in confidences]
bars = ax.barh(
    [f"Topic {tid}\n({lbl})" for tid, lbl in zip(topic_ids, final_labels)],
    confidences, color=colors
)
ax.set_xlabel("Cosine Similarity (Confidence)", fontsize=10)
ax.set_title("Automatic Label Confidence per Topic", fontsize=12, fontweight="bold")
ax.set_xlim(0, 1.0)
for bar, val in zip(bars, confidences):
    ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", fontsize=9)
ax.axvline(x=0.4, color="gray", linestyle="--", linewidth=0.8, label="0.4 threshold")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(CONFIDENCE_PATH, dpi=300, bbox_inches="tight")
plt.close()
print(f"  {CONFIDENCE_PATH}")

# ── STEP 8: semantic validation report ───────────────────────────────────────
print("\n--- Writing semantic validation report ---")
timestamp = datetime.now(timezone.utc).isoformat()
conf_values = topic_labels_df["confidence_score"].astype(float)
avg_conf  = float(conf_values.mean())
min_conf  = float(conf_values.min())
max_conf  = float(conf_values.max())
n_manual  = int((topic_labels_df["manual_label"].str.strip() != "").sum())

report_lines = [
    "# Phase 9 — Semantic Topic Labeling: Validation Report",
    "",
    f"**Project**: Topic Modeling of Online Education using LDA",
    f"**Target**: IEEE Conference / Springer Journal",
    f"**Timestamp**: {timestamp}",
    "",
    "---",
    "",
    "## 1. Overview",
    "",
    "This report documents the automatic semantic labeling of LDA topics using",
    "sentence-transformer embeddings and cosine similarity.",
    "Labels are derived from embedding geometry — no labels are fabricated.",
    "",
    "## 2. Configuration",
    "",
    f"| Parameter | Value |",
    f"|---|---|",
    f"| Embedding model | `{model_name}` |",
    f"| Number of topics (K) | {num_topics} |",
    f"| Top words per topic | {TOP_WORDS} |",
    f"| Candidate labels | {len(config.candidate_labels)} |",
    f"| Manual overrides applied | {n_manual} |",
    "",
    "## 3. Methodology",
    "",
    "1. The top-10 words of each LDA topic are joined into a phrase.",
    "   Underscore-joined bigrams/trigrams are split into natural language.",
    "2. The phrase and all candidate labels are encoded with",
    f"   `{model_name}` into L2-normalised dense vectors.",
    "3. Cosine similarity is computed between each topic embedding and",
    "   every candidate label embedding.",
    "4. The candidate with the highest cosine similarity is selected as",
    "   the automatic label; the similarity score is the confidence.",
    "5. If a manual override exists in `manual_topic_labels.csv`,",
    "   it replaces the automatic label in `final_label`.",
    "",
    "## 4. Results",
    "",
    "| topic_id | top_words | automatic_label | manual_label | final_label | confidence |",
    "|---|---|---|---|---|---|",
]
for _, row in topic_labels_df.iterrows():
    report_lines.append(
        f"| {row['topic_id']} | {row['top_words'][:60]}... | "
        f"{row['automatic_label']} | {row['manual_label'] or '—'} | "
        f"{row['final_label']} | {row['confidence_score']:.4f} |"
    )

report_lines += [
    "",
    "## 5. Confidence Summary",
    "",
    f"| Metric | Value |",
    f"|---|---|",
    f"| Average confidence | {avg_conf:.4f} |",
    f"| Minimum confidence | {min_conf:.4f} |",
    f"| Maximum confidence | {max_conf:.4f} |",
    "",
    "## 6. Candidate Labels Used",
    "",
    ", ".join(f"`{lbl}`" for lbl in config.candidate_labels),
    "",
    "## 7. Discussion",
    "",
    "The automatic labels are assigned based on semantic proximity in the",
    "embedding space of `all-MiniLM-L6-v2`. Topics with higher confidence",
    "scores have a clearer semantic alignment with one candidate label.",
    "Topics with lower confidence scores may represent mixed or ambiguous",
    "themes that span multiple candidate categories.",
    "",
    "**Note**: The current dataset contains only 4 synthetic documents.",
    "Topic words are therefore not representative of real online education",
    "discourse. Labels and confidence scores will change substantially",
    "when a real research dataset is used.",
    "",
    "## 8. Limitations",
    "",
    "- Results are based on synthetic test data (4 documents).",
    "- The candidate label set is domain-specific; labels outside this set",
    "  cannot be assigned automatically.",
    "- Cosine similarity in embedding space does not guarantee human",
    "  interpretability — manual review is recommended.",
    "- The embedding model (`all-MiniLM-L6-v2`) was trained on general",
    "  English text; domain-specific fine-tuning may improve accuracy.",
    "",
    "## 9. Future Improvements",
    "",
    "- Replace synthetic data with a real multi-source online education dataset.",
    "- Expand the candidate label set based on domain expert input.",
    "- Consider fine-tuning the embedding model on education-domain corpora.",
    "- Add inter-rater agreement metrics for manual label validation.",
    "",
    "## 10. Output Files",
    "",
    f"- `results/tables/topic_labels.csv`",
    f"- `results/reports/semantic_validation_report.md`",
    f"- `results/figures/topic_label_similarity_heatmap.png`",
    f"- `results/figures/topic_label_confidence.png`",
]

REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
print(f"  {REPORT_PATH}")

# ── STEP 9: validation ────────────────────────────────────────────────────────
print("\n--- Validation ---")
expected_files = [
    OUTPUT_LABELS_PATH,
    REPORT_PATH,
    HEATMAP_PATH,
    CONFIDENCE_PATH,
]
all_ok = True
for fp in expected_files:
    exists = fp.exists()
    print(f"  {'OK     ' if exists else 'MISSING'} : {fp}")
    if not exists:
        all_ok = False

# content checks
checks = {
    "no empty final_label"      : topic_labels_df["final_label"].str.strip().ne("").all(),
    "no NaN confidence"         : not topic_labels_df["confidence_score"].isna().any(),
    "confidence in [0,1]"       : topic_labels_df["confidence_score"].between(0, 1).all(),
    "correct number of topics"  : len(topic_labels_df) == num_topics,
}
print()
for check, result in checks.items():
    print(f"  {'PASS' if result else 'FAIL'} : {check}")
    if not result:
        all_ok = False

# ── FINAL SUMMARY ─────────────────────────────────────────────────────────────
print()
print("---------------------------------------")
if all_ok:
    print("PHASE 9 COMPLETED")
else:
    print("PHASE 9 INCOMPLETE — fix failures above")
print("---------------------------------------")
print(f"Number of Topics     : {num_topics}")
print(f"Embedding Model Used : {model_name}")
print(f"Average Confidence   : {avg_conf:.4f}")
print(f"Lowest Confidence    : {min_conf:.4f}")
print(f"Highest Confidence   : {max_conf:.4f}")
print()
print("Output Files:")
for fp in expected_files:
    print(f"  {fp}")
print()
print(f"Notebook Location    : notebooks/11_semantic_topic_labeling.ipynb")
print(f"Module Location      : src/topic_labeling/")
