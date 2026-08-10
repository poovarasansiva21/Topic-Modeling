# Phase 11 — Sentiment-Aware Topic Analysis: Report

**Project**: Topic Modeling of Online Education using LDA
**Target**: IEEE Conference / Springer Journal
**Timestamp**: 2026-08-07T03:29:31.440956+00:00

---

## 1. Purpose

This phase integrates sentiment analysis with LDA topic modeling to answer:
- Which educational topics receive **positive** learner opinions?
- Which topics receive **negative** opinions?
- Which topics generate **mixed** (neutral) opinions?

This is a core contribution of the *Multi-Source Temporal and Sentiment-Aware
LDA Framework* — moving beyond topic discovery to topic-level opinion mining.

## 2. Method

| Parameter | Value |
|---|---|
| Sentiment model | `VADER (vaderSentiment 3.3.2)` |
| Positive threshold | compound >= 0.05 |
| Negative threshold | compound <= -0.05 |
| Neutral range | -0.05 < compound < 0.05 |
| Topic assignments | From Phase 10 document_topic_table.csv |
| Text column | `text` (original, unprocessed) |

VADER (Valence Aware Dictionary and sEntiment Reasoner) is used as the
primary sentiment model. It is rule-based, requires no training data,
and is well-suited for short social media and review text.

## 3. Dataset

| Property | Value |
|---|---|
| Total documents | 4 |
| Positive documents | 2 (50.0%) |
| Neutral documents | 0 (0.0%) |
| Negative documents | 2 (50.0%) |
| Average compound score | 0.1779 |
| Source column available | Yes |

## 4. Topic Sentiment Results

| topic_id | topic_label | positive | neutral | negative | avg_compound | doc_count |
|---|---|---|---|---|---|---|
| 0 | Online Learning | 1 | 0 | 0 | 0.3818 | 1 |
| 2 | Video Lectures | 0 | 0 | 1 | -0.1406 | 1 |
| 4 | Discussion Forums | 1 | 0 | 1 | 0.2352 | 2 |

## 5. Key Findings

- **Most positively received topic**: Topic 0 — *Online Learning* (avg compound = 0.3818)
- **Most negatively received topic**: Topic 2 — *Video Lectures* (avg compound = -0.1406)

## 6. Educational Implications

Topics with high positive sentiment indicate areas where learners are
satisfied — these represent strengths of online education platforms.
Topics with negative sentiment highlight pain points that educators and
platform designers should address. Mixed-sentiment topics may represent
areas of ongoing debate or unmet expectations.

This sentiment-topic integration enables targeted interventions:
platform designers can prioritise improvements in negatively-received
topic areas while reinforcing positively-received ones.

## 7. Limitations

- The current dataset contains only **4 synthetic documents**.
  Sentiment patterns are not statistically meaningful at this scale.
- VADER is optimised for English social media text; domain-specific
  fine-tuning may improve accuracy for academic/educational discourse.
- Compound scores near the threshold (±0.05) are borderline cases.

## 8. Future Work

- Replace synthetic data with a real multi-source dataset.
- Evaluate RoBERTa-based sentiment models for higher accuracy.
- Perform temporal sentiment analysis: track sentiment per topic over time.
- Correlate sentiment with learner ratings and course completion rates.

## 9. Output Files

- `results/tables/document_sentiment.csv`
- `results/tables/topic_sentiment.csv`
- `results/tables/source_topic_sentiment.csv`
- `results/figures/topic_sentiment_bar.png`
- `results/figures/topic_sentiment_heatmap.png`
- `results/figures/topic_sentiment_pie.png`
- `results/figures/topic_sentiment_distribution.png`
- `results/figures/sentiment_by_source.png`