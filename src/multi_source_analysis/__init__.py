"""src.multi_source_analysis — Phase 12: Multi-Source Topic Comparison."""

from .comparison import single_source_note, summarise_source_profiles
from .source_analysis import (
    placeholder_figure,
    plot_similarity_heatmap,
    plot_source_sentiment_bar,
    plot_source_topic_distribution,
    plot_source_topic_heatmap,
    plot_source_topic_network,
    write_multi_source_report,
)
from .source_utils import (
    build_network_edges,
    compute_source_similarity,
    compute_source_topic_distribution,
    detect_source_column,
    jaccard_similarity,
    cosine_similarity,
)

__all__ = [
    "detect_source_column",
    "compute_source_topic_distribution",
    "compute_source_similarity",
    "build_network_edges",
    "jaccard_similarity",
    "cosine_similarity",
    "summarise_source_profiles",
    "single_source_note",
    "plot_source_topic_distribution",
    "plot_source_topic_heatmap",
    "plot_similarity_heatmap",
    "plot_source_sentiment_bar",
    "plot_source_topic_network",
    "placeholder_figure",
    "write_multi_source_report",
]
