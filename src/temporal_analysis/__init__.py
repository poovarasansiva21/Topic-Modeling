"""src.temporal_analysis — Phase 10: Temporal Topic Evolution."""

from .temporal_analysis import (
    build_document_topic_table,
    load_inputs,
    plot_area_chart,
    plot_frequency_bar,
    plot_heatmap,
    plot_trend_line,
    write_temporal_report,
)
from .temporal_utils import (
    add_time_period,
    aggregate_topic_evolution,
    choose_granularity,
    detect_date_column,
    make_placeholder_doc_table,
    make_placeholder_evolution,
    parse_dates,
)

__all__ = [
    "load_inputs",
    "build_document_topic_table",
    "plot_trend_line",
    "plot_heatmap",
    "plot_area_chart",
    "plot_frequency_bar",
    "write_temporal_report",
    "parse_dates",
    "detect_date_column",
    "choose_granularity",
    "add_time_period",
    "aggregate_topic_evolution",
    "make_placeholder_doc_table",
    "make_placeholder_evolution",
]
