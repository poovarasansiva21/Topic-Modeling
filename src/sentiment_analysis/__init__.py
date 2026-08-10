"""src.sentiment_analysis — Phase 11: Sentiment-Aware Topic Analysis."""

from .sentiment_analyzer import (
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
from .sentiment_utils import (
    SENTIMENT_COLORS,
    aggregate_by_source,
    aggregate_by_topic,
    compound_to_label,
    load_vader,
    score_dataframe,
    score_text_vader,
)

__all__ = [
    "load_sentiment_model",
    "load_inputs",
    "build_document_sentiment",
    "aggregate_by_topic",
    "aggregate_by_source",
    "plot_sentiment_bar",
    "plot_sentiment_heatmap",
    "plot_sentiment_pie",
    "plot_sentiment_distribution",
    "plot_sentiment_by_source",
    "write_sentiment_report",
    "compound_to_label",
    "score_text_vader",
    "score_dataframe",
    "load_vader",
    "SENTIMENT_COLORS",
]
