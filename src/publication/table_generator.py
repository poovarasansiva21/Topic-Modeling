import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


def build_publication_tables(source_dir: Path, output_dir: Path) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tables: Dict[str, pd.DataFrame] = {}

    topic_summary = source_dir / ".." / "tables" / "data_quality_report.csv"
    if topic_summary.exists():
        tables["Table_01_Dataset_Summary.csv"] = pd.read_csv(topic_summary)

    preprocessing = source_dir / ".." / "tables" / "preprocessing_statistics_report.csv"
    if preprocessing.exists():
        tables["Table_02_Preprocessing_Statistics.csv"] = pd.read_csv(preprocessing)

    hyperparams = source_dir / ".." / "tables" / "lda_topics.csv"
    if hyperparams.exists():
        tables["Table_03_LDA_Hyperparameters.csv"] = pd.read_csv(hyperparams).head(10)

    topic_words = source_dir / ".." / "tables" / "lda_topics.csv"
    if topic_words.exists():
        tables["Table_04_Topic_Words.csv"] = pd.read_csv(topic_words)

    comparison = source_dir / ".." / "tables" / "model_comparison.csv"
    if comparison.exists():
        tables["Table_05_Model_Comparison.csv"] = pd.read_csv(comparison)
    else:
        tables["Table_05_Model_Comparison.csv"] = pd.DataFrame({"note": ["Model comparison table was not available in the existing outputs."]})

    labels = source_dir / ".." / "tables" / "topic_labels.csv"
    if labels.exists():
        tables["Table_06_Semantic_Labels.csv"] = pd.read_csv(labels)

    sentiment = source_dir / ".." / "tables" / "topic_sentiment.csv"
    if sentiment.exists():
        tables["Table_07_Sentiment_By_Topic.csv"] = pd.read_csv(sentiment)

    stability = source_dir / ".." / "tables" / "topic_stability.csv"
    if stability.exists():
        tables["Table_08_Topic_Stability.csv"] = pd.read_csv(stability)

    validation = source_dir / ".." / "tables" / "statistical_validation.csv"
    if validation.exists():
        tables["Table_09_Statistical_Validation.csv"] = pd.read_csv(validation)

    written_paths: List[Path] = []
    for filename, frame in tables.items():
        path = output_dir / filename
        frame.to_csv(path, index=False)
        written_paths.append(path)
    return written_paths
