"""Automatic topic-number selection for baseline LDA."""

from __future__ import annotations

import math

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from gensim.models import CoherenceModel

from .lda_model import train_lda_model


@dataclass
class TopicSelectionResult:
    """Container for topic-number evaluation outputs."""

    metrics: pd.DataFrame
    recommended_k_values: list[int]
    recommendation_table: pd.DataFrame

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _topic_diversity(model, top_n: int = 10) -> float:
    top_terms = []
    for topic_id in range(model.num_topics):
        top_terms.extend([word for word, _ in model.show_topic(topicid=topic_id, topn=top_n)])
    if not top_terms:
        return 0.0
    return len(set(top_terms)) / len(top_terms)


def _perplexity(model, corpus) -> float:
    try:
        log_perplexity = float(model.log_perplexity(corpus))
        return float(math.pow(2.0, -log_perplexity))
    except Exception:
        return float("nan")


def evaluate_topic_number_range(
    token_sequences: list[list[str]],
    k_values: range | list[int] = range(2, 21),
    random_state: int = 42,
    passes: int = 10,
    iterations: int = 100,
    alpha: str | float = "auto",
    eta: str | float = "auto",
    no_below: int = 1,
    no_above: float = 0.8,
    keep_n: int | None = None,
    top_n: int = 10,
) -> pd.DataFrame:
    """Evaluate LDA across a range of topic counts."""

    results: list[dict[str, object]] = []
    for k_value in k_values:
        try:
            model, dictionary, corpus, training_seconds = train_lda_model(
                token_sequences=token_sequences,
                num_topics=int(k_value),
                random_state=random_state,
                passes=passes,
                iterations=iterations,
                alpha=alpha,
                eta=eta,
                no_below=no_below,
                no_above=no_above,
                keep_n=keep_n,
            )

            coherence_model = CoherenceModel(
                model=model,
                texts=token_sequences,
                dictionary=dictionary,
                coherence="c_v",
            )
            coherence_score = float(coherence_model.get_coherence())
            diversity_score = float(_topic_diversity(model, top_n=top_n))
            perplexity_score = float(_perplexity(model, corpus))

            results.append(
                {
                    "k": int(k_value),
                    "coherence_cv": coherence_score,
                    "topic_diversity": diversity_score,
                    "perplexity": perplexity_score,
                    "training_time_seconds": float(training_seconds),
                    "status": "ok",
                }
            )
        except Exception as error:
            results.append(
                {
                    "k": int(k_value),
                    "coherence_cv": float("nan"),
                    "topic_diversity": float("nan"),
                    "perplexity": float("nan"),
                    "training_time_seconds": float("nan"),
                    "status": f"failed: {error}",
                }
            )
    return pd.DataFrame(results)


def recommend_candidate_k_values(
    metrics: pd.DataFrame,
    top_n: int = 5,
    coherence_weight: float = 0.45,
    diversity_weight: float = 0.35,
    perplexity_weight: float = 0.20,
) -> pd.DataFrame:
    """Recommend candidate K values using a transparent composite ranking.

    Lower perplexity is better, while higher coherence and diversity are better.
    The returned table ranks candidates; it does not claim a scientifically final K.
    """

    working = metrics.copy()
    valid = working[working["status"].eq("ok")].copy()
    if valid.empty:
        return valid

    valid = valid.assign(
        coherence_norm=(valid["coherence_cv"] - valid["coherence_cv"].min())
        / (valid["coherence_cv"].max() - valid["coherence_cv"].min() + 1e-9),
        diversity_norm=(valid["topic_diversity"] - valid["topic_diversity"].min())
        / (valid["topic_diversity"].max() - valid["topic_diversity"].min() + 1e-9),
        perplexity_norm=1
        - (
            (valid["perplexity"] - valid["perplexity"].min())
            / (valid["perplexity"].max() - valid["perplexity"].min() + 1e-9)
        ),
    )
    valid["composite_score"] = (
        coherence_weight * valid["coherence_norm"]
        + diversity_weight * valid["diversity_norm"]
        + perplexity_weight * valid["perplexity_norm"]
    )
    valid = valid.sort_values(["composite_score", "coherence_cv", "topic_diversity"], ascending=False)
    return valid.head(top_n).reset_index(drop=True)


def _save_line_plot(df: pd.DataFrame, y_column: str, title: str, ylabel: str, output_path: Path) -> Path:
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.lineplot(data=df, x="k", y=y_column, marker="o", ax=ax, color="#2B6CB0")
    ax.set_title(title)
    ax.set_xlabel("Number of Topics (K)")
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_topic_selection_results(
    metrics: pd.DataFrame,
    output_metrics_path: str | Path,
    output_figure_dir: str | Path,
) -> dict[str, Path]:
    """Persist metrics and the required topic-selection plots."""

    output_metrics = Path(output_metrics_path)
    output_metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_metrics, index=False)

    figure_dir = Path(output_figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = {
        "metrics": output_metrics,
        "coherence": _save_line_plot(metrics, "coherence_cv", "Coherence vs K", "c_v coherence", figure_dir / "coherence_vs_k.png"),
        "diversity": _save_line_plot(metrics, "topic_diversity", "Topic Diversity vs K", "Topic diversity", figure_dir / "diversity_vs_k.png"),
        "perplexity": _save_line_plot(metrics, "perplexity", "Perplexity vs K", "Perplexity", figure_dir / "perplexity_vs_k.png"),
    }
    return saved_paths
