import os
from pathlib import Path
import pandas as pd

from dashboard.config import DATA_FILES


def load_csv(path: Path, default_value=None):
    if not path.exists():
        return default_value
    try:
        return pd.read_csv(path)
    except Exception:
        return default_value


def load_all_data():
    data = {}
    for name, path in DATA_FILES.items():
        data[name] = load_csv(path, pd.DataFrame())
    return data


def get_dataset_stats(data):
    docs = data.get("document_sentiment")
    if docs is None or docs.empty:
        return {
            "document_count": 0,
            "vocabulary_size": 0,
            "average_document_length": 0,
            "source_distribution": pd.DataFrame(),
            "date_range": None,
        }

    doc_count = len(docs)
    avg_len = int(docs["text"].str.len().mean()) if "text" in docs.columns else 0
    source_counts = docs["source"].value_counts() if "source" in docs.columns else pd.Series(dtype="int64")

    if "date" in docs.columns:
        try:
            dates = pd.to_datetime(docs["date"], errors="coerce")
            date_range = {
                "start": dates.min().date().isoformat() if not dates.isna().all() else None,
                "end": dates.max().date().isoformat() if not dates.isna().all() else None,
            }
        except Exception:
            date_range = None
    else:
        date_range = None

    return {
        "document_count": doc_count,
        "vocabulary_size": 0,
        "average_document_length": avg_len,
        "source_distribution": source_counts.rename_axis("source").reset_index(name="count"),
        "date_range": date_range,
    }


def get_topic_lookup(data):
    labels = data.get("topic_labels")
    if labels is None or labels.empty:
        return {}
    lookup = {}
    for _, row in labels.iterrows():
        topic_id = row.get("topic_id")
        label = row.get("final_label") or row.get("automatic_label") or row.get("manual_label") or f"Topic {topic_id}"
        lookup[int(topic_id)] = str(label)
    return lookup
