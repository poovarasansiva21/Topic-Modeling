# Phase 15 — Statistical Validation

## Objective
This report statistically validates the topic modeling framework using existing evaluation outputs without retraining or fabricating new data.

## Dataset
The analysis uses existing project outputs including topic coherence, topic diversity, topic stability, and sentiment scores where available.

## Statistical Methods
- Descriptive statistics (mean, median, standard deviation, variance, min, max)
- Shapiro-Wilk normality test
- Paired comparisons using paired t-tests or Wilcoxon signed-rank tests where appropriate
- Bootstrap 95% confidence intervals
- Cohen's d effect size

## Results
- Topic Coherence: Descriptive statistics only; no paired comparison available.
  - confidence interval: [0.3395, 0.4883]
- Topic Diversity: Descriptive statistics only; no paired comparison available.
  - confidence interval: [0.8000, 0.8000]
- Topic Stability: Descriptive statistics only; no paired comparison available.
  - confidence interval: [0.1000, 0.1000]
- Sentiment Scores: Descriptive statistics only; no paired comparison available.
  - confidence interval: [-0.1406, 0.3818]

## Interpretation
The validation provides a statistical summary of robustness and consistency across the completed topic modeling pipeline.

## Educational Implications
These results can inform how confidently the topic modeling framework should be discussed in educational contexts and how stable the detected topics appear across metrics.

## Limitations
The analysis is based on the current synthetic dataset and the metrics already available in the repository, so conclusions should be interpreted as descriptive and exploratory.

## Future Work
Future extensions can incorporate larger datasets, additional validation metrics, and formal significance testing across more model variants.