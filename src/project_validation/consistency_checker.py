from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import pandas as pd


class ConsistencyChecker:
    """Check for consistency across project outputs and reports."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root

    def check_consistency(self) -> List[Dict[str, object]]:
        results: List[Dict[str, object]] = []
        topic_labels_path = self.project_root / "results" / "tables" / "topic_labels.csv"
        if topic_labels_path.exists():
            labels = pd.read_csv(topic_labels_path)
            results.append({
                "check": "topic_labels_present",
                "status": "pass",
                "details": f"Loaded {len(labels)} topic labels",
            })
        else:
            results.append({"check": "topic_labels_present", "status": "fail", "details": "topic_labels.csv missing"})

        stability_path = self.project_root / "results" / "tables" / "stability_summary.csv"
        if stability_path.exists():
            stability = pd.read_csv(stability_path)
            results.append({
                "check": "stability_summary_present",
                "status": "pass",
                "details": f"Loaded {len(stability)} stability rows",
            })
        else:
            results.append({"check": "stability_summary_present", "status": "fail", "details": "stability_summary.csv missing"})

        sentiment_path = self.project_root / "results" / "tables" / "document_sentiment.csv"
        if sentiment_path.exists():
            sentiment = pd.read_csv(sentiment_path)
            results.append({
                "check": "sentiment_outputs_present",
                "status": "pass",
                "details": f"Loaded {len(sentiment)} sentiment rows",
            })
        else:
            results.append({"check": "sentiment_outputs_present", "status": "fail", "details": "document_sentiment.csv missing"})

        return results
