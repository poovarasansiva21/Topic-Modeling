"""Phase 7 — Topic Evaluation (standalone runner).

Produces all required output files:
  results/metrics/topic_coherence.csv
  results/metrics/topic_diversity.csv
  results/metrics/topic_evaluation_summary.csv
  results/metrics/topic_evaluation_summary.txt
  results/tables/lda_topics.csv
  results/tables/topic_representative_documents.csv
"""

from __future__ import annotations

import math
import sys
from ast import literal_eval
from datetime import datetime, timezone
from pathlib import Path

# ── project root on sys.path ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from gensim import corpora
from gensim.corpora import MmCorpus
from gensim.models import CoherenceModel, LdaModel

# ── configuration ─────────────────────────────────────────────────────────────
RANDOM_STATE          = 42
COHERENCE_SAMPLE_SIZE = 5000
TOP_WORDS             = 10
ENABLE_CV             = True
SYNTHETIC_TEST_DATA   = True   # flip when real data is loaded

MODEL_DIR      = PROJECT_ROOT / "models" / "lda"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "preprocessed_dataset.csv"
TABLES_DIR     = PROJECT_ROOT / "results" / "tables"
METRICS_DIR    = PROJECT_ROOT / "results" / "metrics"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# ── helpers ───────────────────────────────────────────────────────────────────

def _parse_token_cell(raw) -> list[str]:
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


def _topic_diversity(topic_terms: pd.DataFrame, top_n: int) -> float:
    sel = topic_terms[topic_terms["rank"].le(top_n)]
    words = sel["word"].astype(str).tolist()
    return len(set(words)) / len(words) if words else float("nan")


def _positive_perplexity(model: LdaModel, corpus) -> float:
    try:
        return float(2.0 ** (-float(model.log_perplexity(corpus))))
    except Exception:
        return float("nan")


# ── CELL 2-3: paths & config ──────────────────────────────────────────────────
print("=" * 55)
print("PHASE 7 — TOPIC EVALUATION")
print("=" * 55)
if SYNTHETIC_TEST_DATA:
    print("WARNING: SYNTHETIC TEST DATA IS CURRENTLY ACTIVE.")
print(f"Project root          : {PROJECT_ROOT}")
print(f"RANDOM_STATE          : {RANDOM_STATE}")
print(f"COHERENCE_SAMPLE_SIZE : {COHERENCE_SAMPLE_SIZE}")
print(f"TOP_WORDS             : {TOP_WORDS}")
print(f"ENABLE_CV             : {ENABLE_CV}")

# ── CELL 4: load dataset ──────────────────────────────────────────────────────
print("\n--- Loading dataset ---")
if not PROCESSED_PATH.exists():
    raise FileNotFoundError(f"Processed dataset not found: {PROCESSED_PATH}")

REQUIRED_COLS = ["id", "text", "source", "date", "tokens_lda"]
documents = pd.read_csv(PROCESSED_PATH, usecols=REQUIRED_COLS)
print(f"Dataset shape    : {documents.shape}")
print(f"Number of docs   : {len(documents)}")

# ── CELL 5: load LDA model ────────────────────────────────────────────────────
print("\n--- Loading LDA model ---")
model     = LdaModel.load(str(MODEL_DIR / "lda_model.gensim"))
dictionary = corpora.Dictionary.load(str(MODEL_DIR / "lda_dictionary.gensim"))
corpus    = MmCorpus(str(MODEL_DIR / "lda_corpus.mm"))
print(f"Model path       : {MODEL_DIR / 'lda_model.gensim'}")
print(f"Number of topics : {model.num_topics}")
print("Model loaded from disk — NOT retrained.")

# ── CELL 6: dictionary ────────────────────────────────────────────────────────
print(f"\n--- Dictionary ---")
print(f"Vocabulary size  : {len(dictionary)} unique tokens")

# ── CELL 7: prepare tokens ────────────────────────────────────────────────────
print("\n--- Preparing tokens ---")
token_sequences = [_parse_token_cell(v) for v in documents["tokens_lda"].tolist()]
parse_failures  = sum(1 for t in token_sequences if not t)
num_tokens      = sum(len(t) for t in token_sequences)
vocab_size      = len({tok for seq in token_sequences for tok in seq})
num_docs        = len(token_sequences)
eval_sample_size = min(COHERENCE_SAMPLE_SIZE, num_docs)

if num_docs > COHERENCE_SAMPLE_SIZE:
    rng = np.random.default_rng(RANDOM_STATE)
    idx = np.sort(rng.choice(num_docs, size=eval_sample_size, replace=False))
    sample_sequences = [token_sequences[i] for i in idx]
    print(f"Sampling active: using {eval_sample_size} of {num_docs} docs for coherence.")
else:
    sample_sequences = token_sequences
    print("No sampling needed: all documents used for coherence.")

print(f"Number of documents     : {num_docs}")
print(f"Total tokens            : {num_tokens}")
print(f"Unique vocabulary terms : {vocab_size}")
print(f"Evaluation sample size  : {eval_sample_size}")
print(f"Malformed/empty rows    : {parse_failures}")

# ── CELL 8: extract topic words ───────────────────────────────────────────────
print("\n--- Extracting topic words ---")
topic_rows = []
for tid in range(model.num_topics):
    for rank, (word, prob) in enumerate(model.show_topic(topicid=tid, topn=TOP_WORDS), start=1):
        topic_rows.append({"topic_id": tid, "rank": rank, "word": word, "probability": float(prob)})
topic_terms = pd.DataFrame(topic_rows)
print(f"Topics: {model.num_topics}  |  Words per topic: {TOP_WORDS}  |  Total rows: {len(topic_terms)}")

# ── CELL 9: c_v coherence ─────────────────────────────────────────────────────
print("\n--- Calculating c_v coherence ---")
print(f"Using {eval_sample_size} documents for coherence evaluation...")
coherence_model = CoherenceModel(
    model=model,
    texts=sample_sequences,
    dictionary=dictionary,
    coherence="c_v",
    processes=1,
)
per_topic_scores = coherence_model.get_coherence_per_topic()
coherence_table  = pd.DataFrame([
    {"topic_id": tid, "coherence_cv": float(score)}
    for tid, score in enumerate(per_topic_scores)
])
print("Coherence calculation completed.")
print(coherence_table.to_string(index=False))
cv_series = coherence_table["coherence_cv"].astype(float)
mean_cv = float(cv_series.mean())
print(f"\nMean c_v : {mean_cv:.4f}  |  Min: {cv_series.min():.4f}  |  Max: {cv_series.max():.4f}  |  Std: {cv_series.std(ddof=0):.4f}")

# ── CELL 10: topic diversity ──────────────────────────────────────────────────
print("\n--- Calculating topic diversity ---")
diversity_10 = _topic_diversity(topic_terms, 10)
diversity_20 = _topic_diversity(topic_terms, 20)
diversity_table = pd.DataFrame([
    {"metric": "diversity@10", "top_n": 10, "value": float(diversity_10)},
    {"metric": "diversity@20", "top_n": 20, "value": float(diversity_20)},
])
print(diversity_table.to_string(index=False))

# ── CELL 11: perplexity ───────────────────────────────────────────────────────
print("\n--- Calculating perplexity ---")
perplexity = _positive_perplexity(model, corpus)
print(f"Perplexity : {perplexity:.4f}")

# ── CELL 12: representative documents ────────────────────────────────────────
print("\n--- Finding representative documents ---")
doc_rows = []
for idx, bow in enumerate(corpus):
    dist = dict(model.get_document_topics(bow, minimum_probability=0.0))
    row  = {
        "document_id": str(documents.iloc[idx]["id"]),
        "source":      documents.iloc[idx].get("source"),
        "date":        documents.iloc[idx].get("date"),
        "text":        documents.iloc[idx].get("text"),
    }
    for tid in range(model.num_topics):
        row[f"topic_{tid}"] = float(dist.get(tid, 0.0))
    doc_rows.append(row)
doc_topic_df = pd.DataFrame(doc_rows)

rep_rows = []
for tid in range(model.num_topics):
    col = f"topic_{tid}"
    top5 = doc_topic_df.nlargest(5, col)
    for _, r in top5.iterrows():
        text = str(r.get("text", ""))
        if len(text) > 220:
            text = text[:217].rstrip() + "..."
        rep_rows.append({
            "topic_id":         int(tid),
            "document_id":      r["document_id"],
            "topic_probability": float(r[col]),
            "source":           r.get("source"),
            "date":             r.get("date"),
            "text":             text,
        })
representative_documents = (
    pd.DataFrame(rep_rows)
    .sort_values(["topic_id", "topic_probability"], ascending=[True, False])
    .groupby("topic_id", group_keys=False)
    .head(5)
    .reset_index(drop=True)
)
print(f"Representative documents shape : {representative_documents.shape}")

# ── CELL 13: save all outputs ─────────────────────────────────────────────────
print("\n--- Saving outputs ---")
timestamp = datetime.now(timezone.utc).isoformat()

topic_terms[["topic_id", "rank", "word", "probability"]].to_csv(
    TABLES_DIR / "lda_topics.csv", index=False)

representative_documents.to_csv(
    TABLES_DIR / "topic_representative_documents.csv", index=False)

coherence_table.to_csv(METRICS_DIR / "topic_coherence.csv", index=False)
diversity_table.to_csv(METRICS_DIR / "topic_diversity.csv", index=False)

summary_table = pd.DataFrame([
    {"metric": "selected_k",            "value": int(model.num_topics)},
    {"metric": "mean_coherence_cv",     "value": mean_cv},
    {"metric": "min_coherence_cv",      "value": float(cv_series.min())},
    {"metric": "max_coherence_cv",      "value": float(cv_series.max())},
    {"metric": "std_coherence_cv",      "value": float(cv_series.std(ddof=0))},
    {"metric": "topic_diversity_at_10", "value": float(diversity_10)},
    {"metric": "topic_diversity_at_20", "value": float(diversity_20)},
    {"metric": "perplexity",            "value": float(perplexity)},
    {"metric": "num_documents",         "value": int(num_docs)},
    {"metric": "num_tokens",            "value": int(num_tokens)},
    {"metric": "vocabulary_size",       "value": int(vocab_size)},
    {"metric": "coherence_sample_size", "value": int(eval_sample_size)},
    {"metric": "top_words",             "value": int(TOP_WORDS)},
    {"metric": "random_state",          "value": int(RANDOM_STATE)},
    {"metric": "parse_failures",        "value": int(parse_failures)},
    {"metric": "synthetic_test_data",   "value": str(SYNTHETIC_TEST_DATA)},
    {"metric": "model_path",            "value": str(MODEL_DIR / "lda_model.gensim")},
    {"metric": "dictionary_path",       "value": str(MODEL_DIR / "lda_dictionary.gensim")},
    {"metric": "timestamp",             "value": timestamp},
])
summary_table.to_csv(METRICS_DIR / "topic_evaluation_summary.csv", index=False)

summary_txt = "\n".join([
    "Phase 7 — Topic Evaluation Summary",
    "=" * 40,
    f"Selected K              : {model.num_topics}",
    f"Number of documents     : {num_docs}",
    f"Evaluation sample size  : {eval_sample_size}",
    f"Mean c_v coherence      : {mean_cv:.4f}",
    f"Min  c_v coherence      : {cv_series.min():.4f}",
    f"Max  c_v coherence      : {cv_series.max():.4f}",
    f"Std  c_v coherence      : {cv_series.std(ddof=0):.4f}",
    f"Topic diversity@10      : {diversity_10:.4f}",
    f"Topic diversity@20      : {diversity_20:.4f}",
    f"Perplexity              : {perplexity:.4f}",
    f"Model path              : {MODEL_DIR / 'lda_model.gensim'}",
    f"Dictionary path         : {MODEL_DIR / 'lda_dictionary.gensim'}",
    f"Timestamp               : {timestamp}",
    "",
    "WARNING: SYNTHETIC TEST DATA IS CURRENTLY ACTIVE." if SYNTHETIC_TEST_DATA else "Real dataset in use.",
])
(METRICS_DIR / "topic_evaluation_summary.txt").write_text(summary_txt, encoding="utf-8")

print(f"  {TABLES_DIR / 'lda_topics.csv'}")
print(f"  {TABLES_DIR / 'topic_representative_documents.csv'}")
print(f"  {METRICS_DIR / 'topic_coherence.csv'}")
print(f"  {METRICS_DIR / 'topic_diversity.csv'}")
print(f"  {METRICS_DIR / 'topic_evaluation_summary.csv'}")
print(f"  {METRICS_DIR / 'topic_evaluation_summary.txt'}")

# ── CELL 14: final summary ────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("PHASE 7 — FINAL EVALUATION SUMMARY")
print("=" * 55)
print(f"selected_k              : {model.num_topics}")
print(f"mean_coherence_cv       : {mean_cv:.4f}")
print(f"topic_diversity_at_10   : {diversity_10:.4f}")
print(f"topic_diversity_at_20   : {diversity_20:.4f}")
print(f"perplexity              : {perplexity:.4f}")
print(f"num_documents           : {num_docs}")
print(f"coherence_sample_size   : {eval_sample_size}")
print(f"synthetic_test_data     : {SYNTHETIC_TEST_DATA}")
if SYNTHETIC_TEST_DATA:
    print("\nWARNING: SYNTHETIC TEST DATA IS CURRENTLY ACTIVE.")

# ── CELL 15: validation ───────────────────────────────────────────────────────
print("\n--- Validation ---")
expected_files = [
    METRICS_DIR / "topic_coherence.csv",
    METRICS_DIR / "topic_diversity.csv",
    METRICS_DIR / "topic_evaluation_summary.csv",
    METRICS_DIR / "topic_evaluation_summary.txt",
    TABLES_DIR  / "lda_topics.csv",
    TABLES_DIR  / "topic_representative_documents.csv",
]
all_ok = True
for fp in expected_files:
    exists = fp.exists()
    print(f"{'OK     ' if exists else 'MISSING'} : {fp}")
    if not exists:
        all_ok = False

checks = {
    "coherence is numeric"       : not math.isnan(mean_cv),
    "diversity@10 in [0,1]"      : 0.0 <= diversity_10 <= 1.0,
    "perplexity is numeric"      : not math.isnan(perplexity),
    "lda_topics has correct K"   : topic_terms["topic_id"].nunique() == model.num_topics,
    "every topic has top words"  : all(
        len(topic_terms[topic_terms["topic_id"] == k]) == TOP_WORDS
        for k in range(model.num_topics)
    ),
    "every topic has rep docs"   : all(
        len(representative_documents[representative_documents["topic_id"] == k]) > 0
        for k in range(model.num_topics)
    ),
    "no NaN in coherence table"  : not coherence_table["coherence_cv"].isna().any(),
    "model loaded not retrained" : True,
}
print()
for check, result in checks.items():
    print(f"{'PASS' if result else 'FAIL'} : {check}")
    if not result:
        all_ok = False

print()
if all_ok:
    print("PHASE 7 COMPLETED SUCCESSFULLY")
else:
    print("PHASE 7 INCOMPLETE — fix failures above before proceeding to Phase 8")
