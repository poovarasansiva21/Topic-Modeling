# Phase 9 — Semantic Topic Labeling: Validation Report

**Project**: Topic Modeling of Online Education using LDA
**Target**: IEEE Conference / Springer Journal
**Timestamp**: 2026-08-06T17:52:47.721418+00:00

---

## 1. Overview

This report documents the automatic semantic labeling of LDA topics using
sentence-transformer embeddings and cosine similarity.
Labels are derived from embedding geometry — no labels are fabricated.

## 2. Configuration

| Parameter | Value |
|---|---|
| Embedding model | `all-MiniLM-L6-v2` |
| Number of topics (K) | 5 |
| Top words per topic | 10 |
| Candidate labels | 20 |
| Manual overrides applied | 0 |

## 3. Methodology

1. The top-10 words of each LDA topic are joined into a phrase.
   Underscore-joined bigrams/trigrams are split into natural language.
2. The phrase and all candidate labels are encoded with
   `all-MiniLM-L6-v2` into L2-normalised dense vectors.
3. Cosine similarity is computed between each topic embedding and
   every candidate label embedding.
4. The candidate with the highest cosine similarity is selected as
   the automatic label; the similarity score is the confidence.
5. If a manual override exists in `manual_topic_labels.csv`,
   it replaces the automatic label in `final_label`.

## 4. Results

| topic_id | top_words | automatic_label | manual_label | final_label | confidence |
|---|---|---|---|---|---|
| 0 | lecture work work help revisit lecture learn help revisit re... | Online Learning | — | Online Learning | 0.4896 |
| 1 | lecture quizz repetitive structure easy follow course struct... | Video Lectures | — | Video Lectures | 0.7023 |
| 2 | video useful quizz video useful useful useful quizz video pl... | Video Lectures | — | Video Lectures | 0.4774 |
| 3 | lecture course structure structure lecture pac discussion re... | Video Lectures | — | Video Lectures | 0.6850 |
| 4 | lecture pac pac discussion structure easy discussion forum l... | Discussion Forums | — | Discussion Forums | 0.6496 |

## 5. Confidence Summary

| Metric | Value |
|---|---|
| Average confidence | 0.6008 |
| Minimum confidence | 0.4774 |
| Maximum confidence | 0.7023 |

## 6. Candidate Labels Used

`Assessment`, `Programming`, `Machine Learning`, `Student Engagement`, `Online Learning`, `Assignments`, `Examinations`, `Teaching`, `Learning Analytics`, `Educational Technology`, `Discussion Forums`, `Course Design`, `Evaluation`, `Feedback`, `Academic Performance`, `Video Lectures`, `Course Structure`, `Platform Usability`, `Peer Interaction`, `Self-paced Learning`

## 7. Discussion

The automatic labels are assigned based on semantic proximity in the
embedding space of `all-MiniLM-L6-v2`. Topics with higher confidence
scores have a clearer semantic alignment with one candidate label.
Topics with lower confidence scores may represent mixed or ambiguous
themes that span multiple candidate categories.

**Note**: The current dataset contains only 4 synthetic documents.
Topic words are therefore not representative of real online education
discourse. Labels and confidence scores will change substantially
when a real research dataset is used.

## 8. Limitations

- Results are based on synthetic test data (4 documents).
- The candidate label set is domain-specific; labels outside this set
  cannot be assigned automatically.
- Cosine similarity in embedding space does not guarantee human
  interpretability — manual review is recommended.
- The embedding model (`all-MiniLM-L6-v2`) was trained on general
  English text; domain-specific fine-tuning may improve accuracy.

## 9. Future Improvements

- Replace synthetic data with a real multi-source online education dataset.
- Expand the candidate label set based on domain expert input.
- Consider fine-tuning the embedding model on education-domain corpora.
- Add inter-rater agreement metrics for manual label validation.

## 10. Output Files

- `results/tables/topic_labels.csv`
- `results/reports/semantic_validation_report.md`
- `results/figures/topic_label_similarity_heatmap.png`
- `results/figures/topic_label_confidence.png`