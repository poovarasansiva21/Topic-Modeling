import streamlit as st
import pandas as pd
from pathlib import Path

from dashboard.data_loader import load_all_data, get_dataset_stats, get_topic_lookup
from dashboard.visualization import (
    make_bar_chart,
    make_pie_chart,
    make_line_chart,
    make_heatmap,
    make_topic_heatmap,
    make_similarity_matrix,
)
from dashboard.config import PROJECT_ROOT, RESULTS_DIR

st.set_page_config(page_title="Topic Modeling Dashboard", page_icon="📊", layout="wide")


@st.cache_data(show_spinner=False)
def load_dashboard_data():
    return load_all_data()


def safe_display_table(df, title, columns=None):
    if df is None or df.empty:
        st.info(f"No {title.lower()} data available yet.")
        return
    if columns:
        df = df[columns]
    st.dataframe(df, use_container_width=True)


pages = [
    "Project Overview",
    "Dataset Statistics",
    "Topic Explorer",
    "Temporal Analysis",
    "Sentiment Analysis",
    "Model Comparison",
    "Topic Stability",
    "Search Documents",
    "Downloads",
]

st.sidebar.title("Project Navigation")
selection = st.sidebar.radio("Sections", pages)

st.title("A Multi-Source Temporal and Sentiment-Aware LDA Framework with Topic Stability Analysis for Online Education")

if selection == "Project Overview":
    data = load_dashboard_data()
    stats = get_dataset_stats(data)
    labels = get_topic_lookup(data)
    topic_count = len(labels) if labels else 0

    topic_summary = data.get("topic_evaluation_summary")
    coherence = None
    selected_k = None
    if topic_summary is not None and not topic_summary.empty and "value" in topic_summary.columns:
        coherence_value = topic_summary[topic_summary["metric"].astype(str).str.contains("coherence", case=False, na=False)]
        if not coherence_value.empty:
            try:
                coherence = float(coherence_value.iloc[0]["value"])
            except (ValueError, TypeError):
                coherence = None

        selected_k_value = topic_summary[topic_summary["metric"].astype(str).str.contains("selected_k", case=False, na=False)]
        if not selected_k_value.empty:
            try:
                selected_k = int(float(selected_k_value.iloc[0]["value"]))
            except (ValueError, TypeError):
                selected_k = None

    stability_summary = data.get("topic_stability")
    stability_score = None
    if stability_summary is not None and not stability_summary.empty and "stability_score" in stability_summary.columns:
        try:
            stability_score = round(float(stability_summary["stability_score"].mean()), 4)
        except (ValueError, TypeError):
            stability_score = None

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Documents", stats["document_count"])
    col2.metric("Topics", topic_count)
    col3.metric("Selected K", selected_k if selected_k is not None else "N/A")
    col4.metric("Coherence", f"{coherence:.4f}" if coherence is not None else "N/A")
    col5.metric("Stability", f"{stability_score:.4f}" if stability_score is not None else "N/A")

    st.subheader("Project Overview")
    st.write("This dashboard explores the existing topic modeling outputs from the completed research pipeline without retraining any models.")

elif selection == "Dataset Statistics":
    data = load_dashboard_data()
    stats = get_dataset_stats(data)
    st.subheader("Dataset Statistics")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Documents", stats["document_count"])
    c2.metric("Vocabulary Size", stats["vocabulary_size"])
    c3.metric("Average Document Length", stats["average_document_length"])

    if not stats["source_distribution"].empty:
        st.plotly_chart(make_bar_chart(stats["source_distribution"], "source", "count", "Document Count by Source"), use_container_width=True)
        st.plotly_chart(make_pie_chart(stats["source_distribution"], "source", "count", "Source Distribution"), use_container_width=True)
    else:
        st.info("Source distribution data is unavailable.")

    if stats["date_range"]:
        st.caption(f"Date range: {stats['date_range']['start']} to {stats['date_range']['end']}")
    else:
        st.caption("Date range is unavailable in the current output tables.")

elif selection == "Topic Explorer":
    data = load_dashboard_data()
    topics = data.get("lda_topics")
    labels = get_topic_lookup(data)
    if topics is None or topics.empty:
        st.info("No topic table is available yet.")
    else:
        topic_ids = sorted(pd.unique(topics["topic_id"])) if "topic_id" in topics.columns else []
        selected_topic = st.selectbox("Select Topic", topic_ids)
        topic_label = labels.get(selected_topic, f"Topic {selected_topic}")
        st.subheader(f"Topic {selected_topic}: {topic_label}")

        topic_words = topics[topics["topic_id"] == selected_topic]
        if not topic_words.empty:
            st.dataframe(topic_words[["rank", "word", "probability"]].head(10), use_container_width=True)

        rep_docs = data.get("topic_representative_documents")
        if rep_docs is not None and not rep_docs.empty and "topic_id" in rep_docs.columns:
            rep_docs = rep_docs[rep_docs["topic_id"] == selected_topic]
            if not rep_docs.empty:
                st.subheader("Representative Documents")
                st.dataframe(rep_docs[["document_id", "source", "date", "text"]], use_container_width=True)
            else:
                st.info("Representative document data is not available for this topic.")
        else:
            st.info("Representative documents table is missing.")

elif selection == "Temporal Analysis":
    data = load_dashboard_data()
    evolution = data.get("topic_evolution")
    if evolution is None or evolution.empty:
        st.info("Temporal analysis table is unavailable.")
    else:
        st.subheader("Topic Evolution")
        st.plotly_chart(make_line_chart(evolution, "time_period", "relative_frequency", "topic_label", "Topic Trend Over Time"), use_container_width=True)
        st.plotly_chart(make_heatmap(evolution, "time_period", "topic_label", "relative_frequency", "Topic Frequency Heatmap"), use_container_width=True)

elif selection == "Sentiment Analysis":
    data = load_dashboard_data()
    sentiment = data.get("topic_sentiment")
    if sentiment is None or sentiment.empty:
        st.info("Topic sentiment data is unavailable.")
    else:
        st.subheader("Topic Sentiment Summary")
        safe_display_table(sentiment, "topic sentiment", ["topic_id", "topic_label", "positive_documents", "neutral_documents", "negative_documents", "average_compound", "document_count"])
        st.plotly_chart(make_bar_chart(sentiment, "topic_label", "average_compound", "Average Sentiment by Topic"), use_container_width=True)
        st.plotly_chart(make_pie_chart(sentiment[["topic_label", "document_count"]].rename(columns={"document_count": "count"}), "topic_label", "count", "Topic Document Count"), use_container_width=True)

elif selection == "Model Comparison":
    data = load_dashboard_data()
    comparison = data.get("model_comparison")
    if comparison is None or comparison.empty:
        st.info("Model comparison file is missing.")
    else:
        st.subheader("Model Comparison")
        safe_display_table(comparison, "model comparison")

elif selection == "Topic Stability":
    data = load_dashboard_data()
    stability = data.get("topic_stability")
    if stability is None or stability.empty:
        st.info("Topic stability data is unavailable.")
    else:
        st.subheader("Topic Stability")
        safe_display_table(stability, "topic stability")
        st.plotly_chart(make_topic_heatmap(stability), use_container_width=True)
        st.plotly_chart(make_similarity_matrix(stability), use_container_width=True)

elif selection == "Search Documents":
    data = load_dashboard_data()
    docs = data.get("document_sentiment")
    if docs is None or docs.empty:
        st.info("Document-level data is unavailable.")
    else:
        search_term = st.text_input("Search keyword")
        topic_filter = st.selectbox("Filter by topic", ["All"] + [str(x) for x in sorted(pd.unique(docs["dominant_topic"]))]) if "dominant_topic" in docs.columns else ["All"]
        sentiment_filter = st.selectbox("Filter by sentiment", ["All"] + sorted(pd.unique(docs["sentiment"])) if "sentiment" in docs.columns else ["All"])
        source_filter = st.selectbox("Filter by source", ["All"] + sorted(pd.unique(docs["source"])) if "source" in docs.columns else ["All"])

        filtered = docs.copy()
        if search_term:
            filtered = filtered[filtered["text"].astype(str).str.contains(search_term, case=False, na=False)]
        if topic_filter != "All" and "dominant_topic" in filtered.columns:
            filtered = filtered[filtered["dominant_topic"].astype(str) == topic_filter]
        if sentiment_filter != "All" and "sentiment" in filtered.columns:
            filtered = filtered[filtered["sentiment"].astype(str) == sentiment_filter]
        if source_filter != "All" and "source" in filtered.columns:
            filtered = filtered[filtered["source"].astype(str) == source_filter]
        st.dataframe(filtered[["document_id", "text", "dominant_topic", "topic_label", "sentiment", "source", "date"]], use_container_width=True)

elif selection == "Downloads":
    st.subheader("Download Project Outputs")
    files = [
        ("Topic table", RESULTS_DIR / "tables" / "lda_topics.csv"),
        ("Topic evolution", RESULTS_DIR / "tables" / "topic_evolution.csv"),
        ("Topic sentiment", RESULTS_DIR / "tables" / "topic_sentiment.csv"),
        ("Topic stability", RESULTS_DIR / "tables" / "topic_stability.csv"),
        ("Model comparison", RESULTS_DIR / "metrics" / "model_comparison.csv"),
        ("Report summary", RESULTS_DIR / "reports" / "semantic_validation_report.md"),
    ]
    for name, path in files:
        if path.exists():
            with open(path, "rb") as fh:
                st.download_button(label=f"Download {name}", data=fh.read(), file_name=path.name, mime="text/csv" if path.suffix == ".csv" else "text/markdown")
        else:
            st.caption(f"{name} is not available.")

st.sidebar.markdown("---")
st.sidebar.caption(f"Project root: {PROJECT_ROOT}")
