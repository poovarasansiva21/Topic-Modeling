from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = RESULTS_DIR / "reports"
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

DATA_FILES = {
    "lda_topics": TABLES_DIR / "lda_topics.csv",
    "topic_labels": TABLES_DIR / "topic_labels.csv",
    "topic_evolution": TABLES_DIR / "topic_evolution.csv",
    "topic_sentiment": TABLES_DIR / "topic_sentiment.csv",
    "topic_stability": TABLES_DIR / "topic_stability.csv",
    "topic_representative_documents": TABLES_DIR / "topic_representative_documents.csv",
    "document_sentiment": TABLES_DIR / "document_sentiment.csv",
    "document_topic_table": TABLES_DIR / "document_topic_table.csv",
    "source_topic_distribution": TABLES_DIR / "source_topic_distribution.csv",
    "source_similarity": TABLES_DIR / "source_similarity.csv",
    "model_comparison": METRICS_DIR / "model_comparison.csv",
    "topic_coherence": METRICS_DIR / "topic_coherence.csv",
    "topic_diversity": METRICS_DIR / "topic_diversity.csv",
    "topic_evaluation_summary": METRICS_DIR / "topic_evaluation_summary.csv",
}
