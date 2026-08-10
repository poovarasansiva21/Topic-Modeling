# Phase 12 — Multi-Source Topic Comparison: Analysis Report

**Project**: A Multi-Source Temporal and Sentiment-Aware LDA Framework for Topic Modeling of Online Education
**Target**: IEEE Conference / Springer Journal
**Timestamp**: 2026-08-07T05:12:39.950346+00:00

---

## 1. Research Question

**RQ4**: How do educational discussion topics differ across online learning platforms?

## 2. Purpose

This phase compares LDA topic distributions across multiple data sources to identify:
- Platform-specific educational interests
- Common educational challenges shared across platforms
- Shared discussion themes
- Unique platform characteristics

## 3. Datasets Analysed

| Property | Value |
|---|---|
| Sources detected | reddit, reviews |
| Number of sources | 2 |
| Number of LDA topics (K) | 5 |
| Total documents | 4 |

## 4. Topic Distribution by Source

| source | topic_id | topic_label | document_count | percentage |
|---|---|---|---|---|
| reddit | 0 | Online Learning | 1 | 50.0% |
| reddit | 4 | Discussion Forums | 1 | 50.0% |
| reviews | 2 | Video Lectures | 1 | 50.0% |
| reviews | 4 | Discussion Forums | 1 | 50.0% |

## 5. Source Profiles

### reddit
- Documents: 2
- Dominant topic: Topic 0 (Online Learning)
- Topics present: [0, 4]
- Average sentiment: 0.1332 (positive)

### reviews
- Documents: 2
- Dominant topic: Topic 2 (Video Lectures)
- Topics present: [2, 4]
- Average sentiment: 0.2226 (positive)

## 6. Pairwise Source Similarity

| source_A | source_B | jaccard | cosine | shared_topics | unique_topics |
|---|---|---|---|---|---|
| reddit | reviews | 0.3333 | 0.5000 | Discussion Forums | Online Learning, Video Lectures |

## 7. Platform Differences

Topics with high relative frequency in one source but low in another
indicate platform-specific educational interests. Topics present in all
sources represent universal online education themes.

## 8. Educational Implications

- **Shared themes** across platforms represent core online education challenges
  that are platform-agnostic — these are high-priority research targets.
- **Platform-unique themes** suggest that different learner communities
  have distinct needs and discussion patterns.
- Sentiment differences across platforms may reflect differences in
  learner demographics, course quality, or community culture.

## 9. Limitations

- The current dataset contains only **4 synthetic documents** across 2 sources.
  Statistical comparisons are not meaningful at this scale.
- With only 2 documents per source, topic distributions are binary.
- A minimum of ~50 documents per source is recommended for reliable comparison.

## 10. Future Work

- Expand to real multi-source datasets (Coursera, Reddit, YouTube, edX).
- Apply statistical tests (chi-squared, KL divergence) for topic distribution
  differences.
- Perform temporal multi-source comparison to track platform divergence over time.

## 11. Output Files

- `results/tables/source_topic_distribution.csv`
- `results/tables/source_topic_sentiment.csv`
- `results/tables/source_similarity.csv`
- `results/figures/source_topic_distribution.png`
- `results/figures/source_topic_heatmap.png`
- `results/figures/source_similarity_heatmap.png`
- `results/figures/source_sentiment_bar.png`
- `results/figures/source_topic_network.png`
- `results/reports/multi_source_analysis_report.md`