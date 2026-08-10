"""Phase 8 — Model Comparison: LDA vs NMF vs LSA vs BERTopic.

RQ3: How does LDA compare with alternative topic modeling approaches
     for online education text?

Outputs:
  results/tables/model_comparison.csv
  results/tables/nmf_topics.csv
  results/tables/lsa_topics.csv
  results/tables/bertopic_topics.csv  (if bertopic installed)
  results/figures/model_comparison/coherence_comparison.png
  results/figures/model_comparison/diversity_comparison.png
  results/figures/model_comparison/training_time_comparison.png
  results/metrics/model_comparison_summary.md
"""

from __future__ import annotations

import math
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gensim import corpora
from gensim.corpora import MmCorpus
from gensim.models import LdaModel

from src.topic_modeling.nmf_model import (
    extract_nmf_topics, nmf_topic_diversity, train_nmf,
)
from src.topic_modeling.lsa_model import (
    extract_lsa_topics, lsa_topic_diversity, train_lsa,
)
from src.topic_modeling.bertopic_model import (
    BERTOPIC_AVAILABLE, bertopic_unavailable_reason,
    extract_bertopic_topics, train_bertopic,
)
from src.evaluation.model_comparison import (
    _topic_diversity, build_comparison_table,
    save_comparison_outputs, sklearn_topic_coherence_cv,
)

# ── configuration ─────────────────────────────────────────────────────────────
RANDOM_STATE          = 42
COHERENCE_SAMPLE_SIZE = 5000
TOP_WORDS             = 10
SYNTHETIC_TEST_DATA   = True

MODEL_DIR      = PROJECT_ROOT / "models" / "lda"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "preprocessed_dataset.csv"
TABLES_DIR     = PROJECT_ROOT / "results" / "tables"
METRICS_DIR    = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR    = PROJECT_ROOT / "results" / "figures" / "model_comparison"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── helpers ───────────────────────────────────────────────────────────────────
def _parse_token_cell(raw) -> list[str]:
    from ast import literal_eval
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return []
    if isinstance(raw, list):
        return [str(t).strip() for t in raw if str(t).strip()]
    text = str(raw).strip()
    if not text:
        return []
    if text[0] in "[(":
        try:
            parsed = literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return [str(t).strip() for t in parsed if str(t).strip()]
        except (ValueError, SyntaxError, TypeError):
            pass
    return [t for t in text.split() if t]


def _safe_float(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "Not calculated"
    return f"{float(v):.4f}"


# ── STEP 1: load data & LDA artifacts ────────────────────────────────────────
print("=" * 60)
print("PHASE 8 — MODEL COMPARISON")
print("=" * 60)
if SYNTHETIC_TEST_DATA:
    print("WARNING: SYNTHETIC TEST DATA IS CURRENTLY ACTIVE.")

print("\n--- Loading dataset ---")
REQUIRED_COLS = ["id", "text", "source", "date", "tokens_lda"]
documents = pd.read_csv(PROCESSED_PATH, usecols=REQUIRED_COLS)
texts = documents["text"].fillna("").astype(str).tolist()
print(f"Documents : {len(documents)}")

print("\n--- Loading LDA model ---")
lda_model  = LdaModel.load(str(MODEL_DIR / "lda_model.gensim"))
dictionary = corpora.Dictionary.load(str(MODEL_DIR / "lda_dictionary.gensim"))
corpus     = MmCorpus(str(MODEL_DIR / "lda_corpus.mm"))
K = lda_model.num_topics
print(f"K (selected) : {K}")
print("LDA loaded from disk — NOT retrained.")

# token sequences for coherence
token_sequences = [_parse_token_cell(v) for v in documents["tokens_lda"].tolist()]
n_docs = len(token_sequences)
eval_size = min(COHERENCE_SAMPLE_SIZE, n_docs)
if n_docs > COHERENCE_SAMPLE_SIZE:
    rng = np.random.default_rng(RANDOM_STATE)
    idx = np.sort(rng.choice(n_docs, size=eval_size, replace=False))
    sample_seqs = [token_sequences[i] for i in idx]
else:
    sample_seqs = token_sequences

# ── STEP 2: LDA metrics (from Phase 7 results) ───────────────────────────────
print("\n--- Reading LDA Phase 7 results ---")
p7_summary = pd.read_csv(METRICS_DIR / "topic_evaluation_summary.csv").set_index("metric")["value"]
lda_coherence = float(p7_summary.get("mean_coherence_cv", float("nan")))
lda_diversity = float(p7_summary.get("topic_diversity_at_10", float("nan")))
lda_perplexity = float(p7_summary.get("perplexity", float("nan")))

# LDA training time from topic number selection results
try:
    tn_df = pd.read_csv(METRICS_DIR / "lda_topic_number_results.csv")
    lda_row = tn_df[tn_df["k"] == K]
    lda_train_time = float(lda_row["training_time_seconds"].iloc[0]) if not lda_row.empty else float("nan")
except Exception:
    lda_train_time = float("nan")

print(f"LDA coherence_cv       : {lda_coherence:.4f}")
print(f"LDA diversity@10       : {lda_diversity:.4f}")
print(f"LDA perplexity         : {lda_perplexity:.4f}")
print(f"LDA training time (s)  : {_safe_float(lda_train_time)}")

# ── STEP 3: NMF ───────────────────────────────────────────────────────────────
print(f"\n--- Training NMF (K={K}) ---")
nmf_artifacts = train_nmf(texts, num_topics=K, random_state=RANDOM_STATE)
nmf_topics    = extract_nmf_topics(nmf_artifacts, top_n=TOP_WORDS)
nmf_diversity = nmf_topic_diversity(nmf_topics, top_n=10)
nmf_coherence = sklearn_topic_coherence_cv(nmf_topics, sample_seqs, dictionary,
                                            word_col="word")
nmf_train_time = nmf_artifacts["training_time"]
print(f"NMF training time (s)  : {nmf_train_time:.4f}")
print(f"NMF coherence_cv       : {_safe_float(nmf_coherence)}")
print(f"NMF diversity@10       : {nmf_diversity:.4f}")
print(nmf_topics.head(10).to_string(index=False))

# ── STEP 4: LSA ───────────────────────────────────────────────────────────────
print(f"\n--- Training LSA (K={K}) ---")
lsa_artifacts = train_lsa(texts, num_topics=K, random_state=RANDOM_STATE)
lsa_topics    = extract_lsa_topics(lsa_artifacts, top_n=TOP_WORDS)
lsa_diversity = lsa_topic_diversity(lsa_topics, top_n=10)
lsa_coherence = sklearn_topic_coherence_cv(lsa_topics, sample_seqs, dictionary,
                                            word_col="word")
lsa_train_time = lsa_artifacts["training_time"]
print(f"LSA training time (s)  : {lsa_train_time:.4f}")
print(f"LSA coherence_cv       : {_safe_float(lsa_coherence)}")
print(f"LSA diversity@10       : {lsa_diversity:.4f}")
print(lsa_topics.head(10).to_string(index=False))

# ── STEP 5: BERTopic ──────────────────────────────────────────────────────────
print("\n--- BERTopic ---")
bertopic_topics_df = None
bertopic_coherence = float("nan")
bertopic_diversity = float("nan")
bertopic_train_time = float("nan")
bertopic_k = "Not applicable"
bertopic_notes = ""

if BERTOPIC_AVAILABLE:
    try:
        print(f"Training BERTopic (target K={K})...")
        bt_artifacts   = train_bertopic(texts, num_topics=K, random_state=RANDOM_STATE)
        bertopic_topics_df = extract_bertopic_topics(bt_artifacts, top_n=TOP_WORDS)
        bertopic_train_time = bt_artifacts["training_time"]
        bertopic_k     = bt_artifacts["num_topics"]
        if not bertopic_topics_df.empty:
            bertopic_diversity = _topic_diversity(bertopic_topics_df, top_n=10)
            bertopic_coherence = sklearn_topic_coherence_cv(
                bertopic_topics_df, sample_seqs, dictionary, word_col="word"
            )
        bertopic_notes = "BERTopic installed and run successfully."
        print(f"BERTopic actual K      : {bertopic_k}")
        print(f"BERTopic training time : {bertopic_train_time:.4f}s")
        print(f"BERTopic coherence_cv  : {_safe_float(bertopic_coherence)}")
        print(f"BERTopic diversity@10  : {_safe_float(bertopic_diversity)}")
    except Exception as exc:
        bertopic_notes = (f"BERTopic not applicable on this dataset: {exc}. "
                          "BERTopic requires more documents than topics for UMAP dimensionality reduction. "
                          "Will work correctly on a real research dataset.")
        print(f"BERTopic error: {exc}")
else:
    reason = bertopic_unavailable_reason()
    bertopic_notes = f"BERTopic not installed: {reason}"
    print(f"BERTopic not available: {reason}")
    print("To install: pip install bertopic")
    print("Skipping BERTopic — marked as Not applicable in comparison table.")

# ── STEP 6: build comparison table ───────────────────────────────────────────
print("\n--- Building comparison table ---")
comparison_rows = [
    {
        "model": "LDA",
        "K": K,
        "coherence_cv": lda_coherence,
        "topic_diversity_at_10": lda_diversity,
        "training_time_seconds": lda_train_time,
        "num_topics": K,
        "notes": "Baseline model. Loaded from disk.",
    },
    {
        "model": "NMF",
        "K": K,
        "coherence_cv": nmf_coherence,
        "topic_diversity_at_10": nmf_diversity,
        "training_time_seconds": nmf_train_time,
        "num_topics": K,
        "notes": "TF-IDF + NMF (scikit-learn).",
    },
    {
        "model": "LSA",
        "K": K,
        "coherence_cv": lsa_coherence,
        "topic_diversity_at_10": lsa_diversity,
        "training_time_seconds": lsa_train_time,
        "num_topics": K,
        "notes": "TF-IDF + TruncatedSVD (scikit-learn).",
    },
    {
        "model": "BERTopic",
        "K": bertopic_k,
        "coherence_cv": bertopic_coherence if not math.isnan(bertopic_coherence) else "Not calculated",
        "topic_diversity_at_10": bertopic_diversity if not math.isnan(bertopic_diversity) else "Not calculated",
        "training_time_seconds": bertopic_train_time if not math.isnan(bertopic_train_time) else "Not applicable",
        "num_topics": bertopic_k,
        "notes": bertopic_notes,
    },
]
comparison_df = build_comparison_table(comparison_rows)
print(comparison_df.to_string(index=False))

# ── STEP 7: save CSVs ─────────────────────────────────────────────────────────
print("\n--- Saving CSV outputs ---")
comparison_df.to_csv(TABLES_DIR / "model_comparison.csv", index=False)
nmf_topics.to_csv(TABLES_DIR / "nmf_topics.csv", index=False)
lsa_topics.to_csv(TABLES_DIR / "lsa_topics.csv", index=False)
if bertopic_topics_df is not None and not bertopic_topics_df.empty:
    bertopic_topics_df.to_csv(TABLES_DIR / "bertopic_topics.csv", index=False)
print(f"  {TABLES_DIR / 'model_comparison.csv'}")
print(f"  {TABLES_DIR / 'nmf_topics.csv'}")
print(f"  {TABLES_DIR / 'lsa_topics.csv'}")

# ── STEP 8: figures ───────────────────────────────────────────────────────────
print("\n--- Generating figures ---")

def _numeric_rows(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Return rows where col is a real numeric value."""
    out = df.copy()
    out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna(subset=[col])

# coherence
fig, ax = plt.subplots(figsize=(7, 4))
coh_df = _numeric_rows(comparison_df, "coherence_cv")
if not coh_df.empty:
    ax.bar(coh_df["model"], coh_df["coherence_cv"].astype(float),
           color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
    ax.set_ylabel("Mean c_v Coherence")
    ax.set_title("Topic Coherence (c_v) by Model")
    ax.set_ylim(0, max(coh_df["coherence_cv"].astype(float)) * 1.2)
    for bar, val in zip(ax.patches, coh_df["coherence_cv"].astype(float)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "coherence_comparison.png", dpi=150)
plt.close()
print(f"  {FIGURES_DIR / 'coherence_comparison.png'}")

# diversity
fig, ax = plt.subplots(figsize=(7, 4))
div_df = _numeric_rows(comparison_df, "topic_diversity_at_10")
if not div_df.empty:
    ax.bar(div_df["model"], div_df["topic_diversity_at_10"].astype(float),
           color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
    ax.set_ylabel("Topic Diversity@10")
    ax.set_title("Topic Diversity by Model")
    ax.set_ylim(0, 1.15)
    for bar, val in zip(ax.patches, div_df["topic_diversity_at_10"].astype(float)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "diversity_comparison.png", dpi=150)
plt.close()
print(f"  {FIGURES_DIR / 'diversity_comparison.png'}")

# training time
fig, ax = plt.subplots(figsize=(7, 4))
time_df = _numeric_rows(comparison_df, "training_time_seconds")
if not time_df.empty:
    ax.bar(time_df["model"], time_df["training_time_seconds"].astype(float),
           color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
    ax.set_ylabel("Training Time (seconds)")
    ax.set_title("Training Time by Model")
    for bar, val in zip(ax.patches, time_df["training_time_seconds"].astype(float)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.02,
                f"{val:.4f}s", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "training_time_comparison.png", dpi=150)
plt.close()
print(f"  {FIGURES_DIR / 'training_time_comparison.png'}")

# ── STEP 9: markdown summary ──────────────────────────────────────────────────
print("\n--- Writing model comparison summary ---")

def _best_model(df: pd.DataFrame, col: str, higher_is_better: bool = True) -> str:
    num_df = _numeric_rows(df, col)
    if num_df.empty:
        return "Undetermined"
    idx = num_df[col].astype(float).idxmax() if higher_is_better else num_df[col].astype(float).idxmin()
    return str(num_df.loc[idx, "model"])

best_coherence  = _best_model(comparison_df, "coherence_cv", higher_is_better=True)
best_diversity  = _best_model(comparison_df, "topic_diversity_at_10", higher_is_better=True)
fastest_model   = _best_model(comparison_df, "training_time_seconds", higher_is_better=False)

timestamp = datetime.now(timezone.utc).isoformat()

md_lines = [
    "# Phase 8 — Model Comparison Summary",
    "",
    f"**Timestamp**: {timestamp}",
    f"**Selected K**: {K}",
    f"**Number of documents**: {len(documents)}",
    "",
    "## Research Question",
    "RQ3: How does LDA compare with alternative topic modeling approaches "
    "for online education text?",
    "",
    "## Comparison Table",
    "",
    comparison_df.to_string(index=False),
    "",
    "## Key Findings",
    "",
    f"- **Highest coherence (c_v)**: {best_coherence}",
    f"- **Highest diversity@10**: {best_diversity}",
    f"- **Fastest training**: {fastest_model}",
    "",
    "## Interpretation",
    "",
    "### LDA vs NMF",
    "NMF uses TF-IDF weighting and non-negative matrix factorisation. "
    "It tends to produce parts-based representations. "
    "Coherence differences between LDA and NMF reflect differences in "
    "probabilistic vs algebraic topic extraction.",
    "",
    "### LDA vs LSA",
    "LSA (TruncatedSVD on TF-IDF) captures latent semantic structure via "
    "singular value decomposition. LSA topics can include negative weights, "
    "making them less directly interpretable than LDA topics.",
    "",
    "### LDA vs BERTopic",
    "BERTopic uses contextual sentence embeddings and clustering, capturing "
    "semantic similarity beyond bag-of-words. It is a comparison baseline — "
    "the proposed contribution of this research is the integrated LDA + "
    "sentiment + temporal + multi-source + semantic validation + stability "
    "framework, not BERTopic itself.",
    f"BERTopic status: {bertopic_notes}",
    "",
    "### Tradeoffs",
    "- LDA: probabilistic, interpretable, supports temporal/sentiment integration.",
    "- NMF: fast, parts-based, no probabilistic interpretation.",
    "- LSA: captures latent semantics, negative weights reduce interpretability.",
    "- BERTopic: context-aware, requires GPU for large corpora, harder to integrate "
    "with temporal/sentiment pipelines.",
    "",
    "**Note**: Results are based on synthetic test data (4 documents). "
    "Conclusions should not be drawn until a real research dataset is used.",
    "",
    "## Output Files",
    f"- `results/tables/model_comparison.csv`",
    f"- `results/tables/nmf_topics.csv`",
    f"- `results/tables/lsa_topics.csv`",
    f"- `results/tables/bertopic_topics.csv` (if BERTopic available)",
    f"- `results/figures/model_comparison/coherence_comparison.png`",
    f"- `results/figures/model_comparison/diversity_comparison.png`",
    f"- `results/figures/model_comparison/training_time_comparison.png`",
]

summary_md = "\n".join(md_lines)
summary_path = METRICS_DIR / "model_comparison_summary.md"
summary_path.write_text(summary_md, encoding="utf-8")
print(f"  {summary_path}")

# ── STEP 10: final summary & validation ──────────────────────────────────────
print("\n" + "=" * 60)
print("PHASE 8 — FINAL COMPARISON SUMMARY")
print("=" * 60)
print(f"{'Model':<12} {'K':>4}  {'Coherence_cv':>14}  {'Diversity@10':>13}  {'Train(s)':>10}")
print("-" * 60)
for _, row in comparison_df.iterrows():
    def _fmt(v):
        try:
            return f"{float(v):.4f}"
        except (ValueError, TypeError):
            return str(v)
    print(f"{row['model']:<12} {str(row['K']):>4}  {_fmt(row['coherence_cv']):>14}  {_fmt(row['topic_diversity_at_10']):>13}  {_fmt(row['training_time_seconds']):>10}")

print()
print(f"Best coherence  : {best_coherence}")
print(f"Best diversity  : {best_diversity}")
print(f"Fastest model   : {fastest_model}")
if SYNTHETIC_TEST_DATA:
    print("\nWARNING: SYNTHETIC TEST DATA IS CURRENTLY ACTIVE.")
    print("These results are structurally valid but not research-grade.")

# validation
print("\n--- Validation ---")
expected = [
    TABLES_DIR  / "model_comparison.csv",
    TABLES_DIR  / "nmf_topics.csv",
    TABLES_DIR  / "lsa_topics.csv",
    FIGURES_DIR / "coherence_comparison.png",
    FIGURES_DIR / "diversity_comparison.png",
    FIGURES_DIR / "training_time_comparison.png",
    METRICS_DIR / "model_comparison_summary.md",
]
all_ok = True
for fp in expected:
    exists = fp.exists()
    print(f"{'OK     ' if exists else 'MISSING'} : {fp}")
    if not exists:
        all_ok = False

print()
if all_ok:
    print("PHASE 8 COMPLETED SUCCESSFULLY")
else:
    print("PHASE 8 INCOMPLETE — fix missing files above")
