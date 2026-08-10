# A Multi-Source Temporal and Sentiment-Aware LDA Framework with Topic Stability Analysis for Online Education

## Abstract
This paper presents a multi-source topic modeling framework for online education discussion data that integrates temporal analysis, sentiment analysis, semantic topic labeling, and topic stability evaluation. The framework leverages existing LDA-based analyses and project outputs to investigate how latent topics emerge from online educational discussions, how they evolve over time, and how they vary by sentiment and source. The study uses previously generated topic coherence, diversity, stability, and sentiment metrics to support a structured evaluation of the proposed pipeline. The resulting workflow is designed to support reproducible analysis of educational discourse and to provide publication-ready assets for downstream reporting. The work emphasizes interpretability, robustness, and reuse of existing project outputs rather than retraining or introducing new synthetic results.

## Keywords
topic modeling, online education, sentiment analysis, temporal analysis, LDA, topic stability

## 1. Introduction
Online education generates large volumes of discussion data across multiple sources, including course reviews, forums, and social platforms. Understanding the latent themes in these discussions is important for educators, researchers, and platform designers. This project extends prior topic modeling work by integrating multiple analytical layers into a unified research workflow.

## 2. Literature Review
Prior work on topic modeling in education has focused on extracting themes from learner-generated content, often using LDA or related approaches. The present project builds on those ideas by combining temporal analysis, sentiment analysis, semantic labeling, and stability assessment in a single framework.

## 3. Research Gap
Existing educational topic modeling studies often analyze a single source or a single evaluation dimension. The present framework addresses this gap by combining multi-source analysis, temporal evolution, sentiment variation, semantic interpretation, and stability assessment within one reproducible pipeline.

## 4. Proposed Framework
The proposed framework integrates preprocessing, topic modeling, semantic labeling, temporal analysis, sentiment analysis, stability analysis, and visualization. It reuses the completed project outputs and supports reproducible generation of research figures, tables, and manuscript assets.

## 5. Methodology
The methodology uses the existing processed dataset and previously generated outputs from the completed project phases. Topic modeling is based on the production LDA model, while semantic labels, temporal trends, sentiment summaries, and stability metrics are reused from the existing results tables and reports.

## 6. Experimental Setup
The experimental setup relies on the existing results stored under the results directory. These include topic coherence, diversity, topic stability, sentiment summaries, and model comparison artifacts generated in earlier phases of the project.

## 7. Results
The project outputs include topic coherence and diversity summaries, topic stability metrics, temporal topic trends, and sentiment summaries. These outputs are used to support the paper narrative without fabricating additional results.

### Figure Placement
Figure 1. Overall workflow of the proposed framework.
Figure 2. Data preprocessing pipeline used to transform the raw education text into the final analysis-ready corpus.
Figure 3. Representative LDA topic word distribution for the online education corpus.
Figure 4. Topic coherence scores for the selected LDA topic model.
Figure 5. Model comparison across LDA, NMF, LSA, and BERTopic baselines.
Figure 6. Semantic topic labels inferred for the discovered topics.
Figure 7. Temporal topic evolution across the analyzed period.
Figure 8. Sentiment distribution across the discovered topics.
Figure 9. Topic stability under repeated seeded LDA training runs.
Figure 10. Interactive dashboard view of the research workflow outputs.

### Table Placement
Table 1. Dataset summary.
Table 2. Preprocessing statistics.
Table 3. LDA hyperparameters.
Table 4. Topic words.
Table 5. Model comparison.
Table 6. Semantic labels.
Table 7. Sentiment by topic.
Table 8. Topic stability statistics.
Table 9. Statistical validation summary.

## 8. Discussion
The integrated framework provides a practical and interpretable approach for studying educational discussions. The combination of semantic labeling and stability analysis makes the discovered topics easier to interpret and more robust to stochastic variation.

## 9. Threats to Validity
Potential threats to validity include the synthetic nature of the current dataset, the limited number of documents, and the dependence on existing preprocessing choices. These factors constrain the generalizability of the findings.

## 10. Limitations
The analysis is limited by the available dataset size and by the fact that the paper is built from existing project outputs rather than a new experimental campaign.

## 11. Future Work
Future work may extend the framework to larger, real-world educational datasets, incorporate additional models, and evaluate the approach across more domains and time periods.

## 12. Conclusion
This project demonstrates a reproducible and publication-oriented workflow for topic modeling in online education. By combining temporal, sentiment, semantic, and stability analyses, it provides a richer basis for interpreting educational discussion topics.

## 13. Acknowledgements
The authors would like to acknowledge the existing project outputs and the completed phases that made this manuscript generation workflow possible.

## 14. References
Placeholder references to be verified manually before submission.