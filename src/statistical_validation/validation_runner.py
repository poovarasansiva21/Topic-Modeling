import logging
from pathlib import Path
from typing import List, Dict

import pandas as pd

from src.config import PROJECT_ROOT, RESULTS_DIR
from .statistical_tests import validate_metric

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_existing_metrics() -> Dict[str, pd.Series]:
    metrics: Dict[str, pd.Series] = {}
    base = PROJECT_ROOT / "results"

    coherence_path = base / "metrics" / "topic_coherence.csv"
    if coherence_path.exists():
        coherence_df = pd.read_csv(coherence_path)
        metrics["Topic Coherence"] = coherence_df["coherence_cv"]
    else:
        logger.warning("Missing topic coherence file: %s", coherence_path)

    diversity_path = base / "metrics" / "topic_diversity.csv"
    if diversity_path.exists():
        diversity_df = pd.read_csv(diversity_path)
        if "value" in diversity_df.columns:
            metrics["Topic Diversity"] = diversity_df["value"]
    else:
        logger.warning("Missing topic diversity file: %s", diversity_path)

    stability_path = base / "tables" / "topic_stability.csv"
    if stability_path.exists():
        stability_df = pd.read_csv(stability_path)
        if "stability_score" in stability_df.columns:
            metrics["Topic Stability"] = stability_df["stability_score"]
    else:
        logger.warning("Missing topic stability file: %s", stability_path)

    sentiment_path = base / "tables" / "topic_sentiment.csv"
    if sentiment_path.exists():
        sentiment_df = pd.read_csv(sentiment_path)
        if "average_compound" in sentiment_df.columns:
            metrics["Sentiment Scores"] = sentiment_df["average_compound"]
    else:
        logger.warning("Missing topic sentiment file: %s", sentiment_path)

    return metrics


def run_statistical_validation() -> Dict[str, object]:
    metrics = load_existing_metrics()
    rows: List[Dict[str, object]] = []

    for name, series in metrics.items():
        rows.append(validate_metric(name, series))

    validation_df = pd.DataFrame(rows)
    output_path = RESULTS_DIR / "tables" / "statistical_validation.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    validation_df.to_csv(output_path, index=False)

    report_path = RESULTS_DIR / "reports" / "statistical_validation_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(build_report(validation_df), encoding="utf-8")

    figures_dir = RESULTS_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    create_figures(validation_df, figures_dir)

    return {
        "validation_df": validation_df,
        "output_path": output_path,
        "report_path": report_path,
        "figures_dir": figures_dir,
    }


def build_report(validation_df: pd.DataFrame) -> str:
    lines = [
        "# Phase 15 — Statistical Validation",
        "",
        "## Objective",
        "This report statistically validates the topic modeling framework using existing evaluation outputs without retraining or fabricating new data.",
        "",
        "## Dataset",
        "The analysis uses existing project outputs including topic coherence, topic diversity, topic stability, and sentiment scores where available.",
        "",
        "## Statistical Methods",
        "- Descriptive statistics (mean, median, standard deviation, variance, min, max)",
        "- Shapiro-Wilk normality test",
        "- Paired comparisons using paired t-tests or Wilcoxon signed-rank tests where appropriate",
        "- Bootstrap 95% confidence intervals",
        "- Cohen's d effect size",
        "",
        "## Results",
    ]

    if validation_df.empty:
        lines.append("No metrics were available for validation.")
    else:
        for _, row in validation_df.iterrows():
            lines.append(f"- {row['metric']}: {row['interpretation']}")
            if pd.notna(row['p_value']):
                lines.append(f"  - p-value: {row['p_value']:.4f}")
            if pd.notna(row['effect_size']):
                lines.append(f"  - effect size: {row['effect_size']:.4f}")
            lines.append(f"  - confidence interval: {row['confidence_interval']}")

    lines.extend([
        "",
        "## Interpretation",
        "The validation provides a statistical summary of robustness and consistency across the completed topic modeling pipeline.",
        "",
        "## Educational Implications",
        "These results can inform how confidently the topic modeling framework should be discussed in educational contexts and how stable the detected topics appear across metrics.",
        "",
        "## Limitations",
        "The analysis is based on the current synthetic dataset and the metrics already available in the repository, so conclusions should be interpreted as descriptive and exploratory.",
        "",
        "## Future Work",
        "Future extensions can incorporate larger datasets, additional validation metrics, and formal significance testing across more model variants.",
    ])
    return "\n".join(lines)


def create_figures(validation_df: pd.DataFrame, figures_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if validation_df.empty:
        return

    metrics = validation_df["metric"].tolist()
    values = []
    for _, row in validation_df.iterrows():
        values.append(row["mean"])

    fig, ax = plt.subplots(figsize=(8, 4), dpi=300)
    ax.bar(metrics, values, color="steelblue")
    ax.set_title("Metric Means")
    ax.set_ylabel("Mean Value")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(figures_dir / "coherence_distribution.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4), dpi=300)
    ax.bar(metrics, [row["std"] for _, row in validation_df.iterrows()], color="seagreen")
    ax.set_title("Metric Standard Deviations")
    ax.set_ylabel("Standard Deviation")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(figures_dir / "stability_distribution.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4), dpi=300)
    boxplot = ax.boxplot([row["mean"] for _, row in validation_df.iterrows()])
    ax.set_xticks(range(1, len(metrics) + 1))
    ax.set_xticklabels(metrics, rotation=45)
    ax.set_title("Metric Boxplot")
    ax.set_ylabel("Metric Summary")
    fig.tight_layout()
    fig.savefig(figures_dir / "boxplot_metrics.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4), dpi=300)
    ax.bar(metrics, [1 if row["p_value"] is not None and row["p_value"] < 0.05 else 0 for _, row in validation_df.iterrows()], color="crimson")
    ax.set_title("Significant Metrics")
    ax.set_ylabel("Significant (1/0)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(figures_dir / "bootstrap_confidence_intervals.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4), dpi=300)
    effect_sizes = [row["effect_size"] if row["effect_size"] is not None else 0 for _, row in validation_df.iterrows()]
    ax.bar(metrics, effect_sizes, color="darkorange")
    ax.set_title("Effect Sizes")
    ax.set_ylabel("Cohen's d")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(figures_dir / "effect_size_plot.png", dpi=300)
    plt.close(fig)


def main() -> Dict[str, object]:
    return run_statistical_validation()
