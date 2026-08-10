# Phase 13 — Topic Stability Analysis

## Purpose

This phase evaluates how stable LDA topics remain when the same corpus and topic count are trained with different random seeds. The analysis is designed to strengthen the research novelty of the project by emphasizing topic robustness across stochastic training runs.

## Methodology

- Selected topic count (K): 5
- Random seeds used: 42, 100, 123, 500, 999
- Each seed-trained model was compared against the existing production LDA model using top-term sets extracted from the learned topics.
- Topic stability was measured using Jaccard similarity, topic-overlap ratio, and a composite stability score.

## Metrics

- Jaccard similarity: overlap between the top-term sets of matched topics.
- Topic overlap: the shared-term ratio between matched topics.
- Stability score: the mean of Jaccard similarity and topic overlap.

## Results

- Average stability across all seeds: 0.1000
- Highest stability: 0.1000
- Lowest stability: 0.1000

### Seed-level summary

| seed | average_stability | minimum_stability | maximum_stability | standard_deviation |
|---|---:|---:|---:|---:|
| 42 | 0.1000 | 0.1000 | 0.1000 | 0.0000 |
| 100 | 0.1000 | 0.1000 | 0.1000 | 0.0000 |
| 123 | 0.1000 | 0.1000 | 0.1000 | 0.0000 |
| 500 | 0.1000 | 0.1000 | 0.1000 | 0.0000 |
| 999 | 0.1000 | 0.1000 | 0.1000 | 0.0000 |

## Interpretation

Higher stability scores indicate that a topic is consistently recovered across stochastic LDA runs. Stable topics are stronger candidates for publication discussion and downstream interpretation because they appear more robust to initialization effects.

## Research Contribution

This phase contributes a stability-focused perspective to the LDA framework. Rather than treating topic discovery as a single-run outcome, the analysis quantifies how resilient the detected topics are under repeated training conditions, making the framework more scientifically rigorous.

## Limitations

- This analysis uses a small synthetic dataset, so stability values should be interpreted as illustrative rather than definitive.
- Topic stability depends on preprocessing choices and the selected term cut-off.
- A larger real-world dataset would provide stronger evidence for the proposed stability framework.

## Future Work

- Extend the analysis to larger corpora and multiple domains.
- Compare stability across different topic counts and preprocessing pipelines.
- Integrate stability metrics with temporal and sentiment-aware topic analysis for a richer publication story.