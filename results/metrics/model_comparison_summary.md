# Phase 8 — Model Comparison Summary

**Timestamp**: 2026-08-06T17:39:20.279304+00:00
**Selected K**: 5
**Number of documents**: 4

## Research Question
RQ3: How does LDA compare with alternative topic modeling approaches for online education text?

## Comparison Table

   model              K   coherence_cv topic_diversity_at_10 training_time_seconds     num_topics                                                                                                                                                                                                                                                                            notes
     LDA              5       0.405796                   0.8              0.021007              5                                                                                                                                                                                                                                                Baseline model. Loaded from disk.
     NMF              5       0.337966                  0.44              0.020235              5                                                                                                                                                                                                                                                     TF-IDF + NMF (scikit-learn).
     LSA              5       0.172912                  0.55              0.006144              5                                                                                                                                                                                                                                            TF-IDF + TruncatedSVD (scikit-learn).
BERTopic Not applicable Not calculated        Not calculated        Not applicable Not applicable BERTopic not applicable on this dataset: Cannot use scipy.linalg.eigh for sparse A with k >= N. Use scipy.linalg.eigh(A.toarray()) or reduce k.. BERTopic requires more documents than topics for UMAP dimensionality reduction. Will work correctly on a real research dataset.

## Key Findings

- **Highest coherence (c_v)**: LDA
- **Highest diversity@10**: LDA
- **Fastest training**: LSA

## Interpretation

### LDA vs NMF
NMF uses TF-IDF weighting and non-negative matrix factorisation. It tends to produce parts-based representations. Coherence differences between LDA and NMF reflect differences in probabilistic vs algebraic topic extraction.

### LDA vs LSA
LSA (TruncatedSVD on TF-IDF) captures latent semantic structure via singular value decomposition. LSA topics can include negative weights, making them less directly interpretable than LDA topics.

### LDA vs BERTopic
BERTopic uses contextual sentence embeddings and clustering, capturing semantic similarity beyond bag-of-words. It is a comparison baseline — the proposed contribution of this research is the integrated LDA + sentiment + temporal + multi-source + semantic validation + stability framework, not BERTopic itself.
BERTopic status: BERTopic not applicable on this dataset: Cannot use scipy.linalg.eigh for sparse A with k >= N. Use scipy.linalg.eigh(A.toarray()) or reduce k.. BERTopic requires more documents than topics for UMAP dimensionality reduction. Will work correctly on a real research dataset.

### Tradeoffs
- LDA: probabilistic, interpretable, supports temporal/sentiment integration.
- NMF: fast, parts-based, no probabilistic interpretation.
- LSA: captures latent semantics, negative weights reduce interpretability.
- BERTopic: context-aware, requires GPU for large corpora, harder to integrate with temporal/sentiment pipelines.

**Note**: Results are based on synthetic test data (4 documents). Conclusions should not be drawn until a real research dataset is used.

## Output Files
- `results/tables/model_comparison.csv`
- `results/tables/nmf_topics.csv`
- `results/tables/lsa_topics.csv`
- `results/tables/bertopic_topics.csv` (if BERTopic available)
- `results/figures/model_comparison/coherence_comparison.png`
- `results/figures/model_comparison/diversity_comparison.png`
- `results/figures/model_comparison/training_time_comparison.png`