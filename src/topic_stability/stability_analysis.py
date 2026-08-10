"""End-to-end topic stability analysis for Phase 13."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import PROJECT_ROOT, RESULTS_DIR
from .stability_metrics import (
    compute_topic_level_stability,
    jaccard_similarity,
    summarize_stability,
)
from .stability_utils import (
    DEFAULT_SEEDS,
    build_topic_term_sets,
    get_selected_k,
    load_processed_dataset,
    load_reference_model,
    load_topic_labels,
    train_seeded_models,
)

logger = logging.getLogger(__name__)


def _ensure_output_dirs() -> tuple[Path, Path, Path]:
    tables_dir = RESULTS_DIR / "tables"
    figures_dir = RESULTS_DIR / "figures"
    reports_dir = RESULTS_DIR / "reports"
    for directory in (tables_dir, figures_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return tables_dir, figures_dir, reports_dir


def _save_boxplot(stability_df: pd.DataFrame, out_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=stability_df, x="seed", y="stability_score", ax=ax, color="#5DA5DA")
    ax.set_title("Topic Stability by Seed", fontsize=13, fontweight="bold")
    ax.set_xlabel("Random Seed")
    ax.set_ylabel("Stability Score")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _save_heatmap(stability_df: pd.DataFrame, out_path: Path) -> None:
    pivot = stability_df.pivot_table(index="seed", columns="topic_id", values="stability_score", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(max(6, len(pivot.columns) * 1.4), max(4, len(pivot.index) * 1.2)))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlGnBu", linewidths=0.3, ax=ax)
    ax.set_title("Topic Stability Heatmap", fontsize=13, fontweight="bold")
    ax.set_xlabel("Topic ID")
    ax.set_ylabel("Seed")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _save_overlap_matrix(models: list[dict[str, Any]], out_path: Path) -> None:
    seeds = [entry["seed"] for entry in models]
    term_sets = {entry["seed"]: build_topic_term_sets(entry["model"]) for entry in models}
    matrix = pd.DataFrame(index=seeds, columns=seeds, dtype=float)
    for seed_a in seeds:
        for seed_b in seeds:
            if seed_a == seed_b:
                matrix.loc[seed_a, seed_b] = 1.0
                continue
            scores = []
            for topic_id_a in term_sets[seed_a]:
                best_score = max(
                    (jaccard_similarity(term_sets[seed_a][topic_id_a], term_sets[seed_b][topic_id_b]) for topic_id_b in term_sets[seed_b]),
                    default=0.0,
                )
                scores.append(best_score)
            matrix.loc[seed_a, seed_b] = round(float(sum(scores) / len(scores)), 4) if scores else 0.0

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(matrix.astype(float), annot=True, fmt=".2f", cmap="Greens", linewidths=0.3, ax=ax)
    ax.set_title("Topic Overlap Matrix", fontsize=13, fontweight="bold")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Seed")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _save_similarity_network(models: list[dict[str, Any]], out_path: Path) -> None:
    seeds = [entry["seed"] for entry in models]
    term_sets = {entry["seed"]: build_topic_term_sets(entry["model"]) for entry in models}
    scores = {}
    for i, seed_a in enumerate(seeds):
        for seed_b in seeds[i + 1 :]:
            score = 0.0
            if seed_a != seed_b:
                for topic_id_a in term_sets[seed_a]:
                    score += max(
                        (jaccard_similarity(term_sets[seed_a][topic_id_a], term_sets[seed_b][topic_id_b]) for topic_id_b in term_sets[seed_b]),
                        default=0.0,
                    )
                score = score / max(len(term_sets[seed_a]), 1)
            scores[(seed_a, seed_b)] = round(score, 4)

    fig, ax = plt.subplots(figsize=(8, 5))
    n = len(seeds)
    angles = [2 * 3.14159 * i / max(n, 1) for i in range(n)]
    positions = [(0.5 + 0.28 * (1 if i % 2 == 0 else -1) * 0.7, 0.5 + 0.28 * (1 if i % 2 == 0 else -1) * 0.7) for i in range(n)]
    positions = [(0.5 + 0.3 * __import__("math").cos(theta), 0.5 + 0.3 * __import__("math").sin(theta)) for theta in angles]
    for i, seed in enumerate(seeds):
        x, y = positions[i]
        ax.scatter(x, y, s=300, color="#4C78A8", zorder=3)
        ax.text(x + 0.03, y + 0.02, f"Seed {seed}", fontsize=9)
    for (seed_a, seed_b), weight in scores.items():
        if weight <= 0:
            continue
        x1, y1 = positions[seeds.index(seed_a)]
        x2, y2 = positions[seeds.index(seed_b)]
        ax.plot([x1, x2], [y1, y2], color="#69B3E7", linewidth=1 + 3 * weight, alpha=0.7)
    ax.set_title("Topic Similarity Network", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _write_report(
    out_path: Path,
    *,
    selected_k: int,
    seeds: list[int],
    stability_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    average_stability: float,
    highest_stability: float,
    lowest_stability: float,
) -> None:
    lines = [
        "# Phase 13 — Topic Stability Analysis",
        "",
        "## Purpose",
        "",
        "This phase evaluates how stable LDA topics remain when the same corpus and topic count are trained with different random seeds. The analysis is designed to strengthen the research novelty of the project by emphasizing topic robustness across stochastic training runs.",
        "",
        "## Methodology",
        "",
        f"- Selected topic count (K): {selected_k}",
        f"- Random seeds used: {', '.join(map(str, seeds))}",
        "- Each seed-trained model was compared against the existing production LDA model using top-term sets extracted from the learned topics.",
        "- Topic stability was measured using Jaccard similarity, topic-overlap ratio, and a composite stability score.",
        "",
        "## Metrics",
        "",
        "- Jaccard similarity: overlap between the top-term sets of matched topics.",
        "- Topic overlap: the shared-term ratio between matched topics.",
        "- Stability score: the mean of Jaccard similarity and topic overlap.",
        "",
        "## Results",
        "",
        f"- Average stability across all seeds: {average_stability:.4f}",
        f"- Highest stability: {highest_stability:.4f}",
        f"- Lowest stability: {lowest_stability:.4f}",
        "",
        "### Seed-level summary",
        "",
        "| seed | average_stability | minimum_stability | maximum_stability | standard_deviation |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            f"| {int(row['seed'])} | {float(row['average_stability']):.4f} | {float(row['minimum_stability']):.4f} | {float(row['maximum_stability']):.4f} | {float(row['standard_deviation']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Higher stability scores indicate that a topic is consistently recovered across stochastic LDA runs. Stable topics are stronger candidates for publication discussion and downstream interpretation because they appear more robust to initialization effects.",
            "",
            "## Research Contribution",
            "",
            "This phase contributes a stability-focused perspective to the LDA framework. Rather than treating topic discovery as a single-run outcome, the analysis quantifies how resilient the detected topics are under repeated training conditions, making the framework more scientifically rigorous.",
            "",
            "## Limitations",
            "",
            "- This analysis uses a small synthetic dataset, so stability values should be interpreted as illustrative rather than definitive.",
            "- Topic stability depends on preprocessing choices and the selected term cut-off.",
            "- A larger real-world dataset would provide stronger evidence for the proposed stability framework.",
            "",
            "## Future Work",
            "",
            "- Extend the analysis to larger corpora and multiple domains.",
            "- Compare stability across different topic counts and preprocessing pipelines.",
            "- Integrate stability metrics with temporal and sentiment-aware topic analysis for a richer publication story.",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_topic_stability_analysis(
    seeds: list[int] | None = None,
    top_n: int = 10,
) -> dict[str, Any]:
    """Run the full topic stability analysis pipeline."""
    tables_dir, figures_dir, reports_dir = _ensure_output_dirs()
    seed_list = list(seeds or DEFAULT_SEEDS)

    dataset = load_processed_dataset()
    token_sequences = [
        [token for token in row.split() if token]
        for row in dataset["tokens_lda"].fillna("").astype(str).tolist()
    ]
    topic_labels = load_topic_labels()
    selected_k = get_selected_k(topic_labels)

    reference_model = load_reference_model(PROJECT_ROOT / "models" / "lda" / "lda_model.gensim")
    reference_terms = build_topic_term_sets(reference_model, top_n=top_n)

    seeded_models = train_seeded_models(token_sequences, num_topics=selected_k, seeds=seed_list)

    stability_rows: list[dict[str, Any]] = []
    for entry in seeded_models:
        candidate_terms = build_topic_term_sets(entry["model"], top_n=top_n)
        topic_rows = compute_topic_level_stability(reference_terms, candidate_terms, seed=int(entry["seed"]))
        stability_rows.extend(topic_rows.to_dict("records"))

    stability_df = pd.DataFrame(stability_rows)
    if stability_df.empty:
        stability_df = pd.DataFrame(columns=["seed", "topic_id", "matched_reference_topic", "jaccard_similarity", "topic_overlap", "stability_score"])
    stability_df = stability_df.sort_values(["seed", "topic_id"]).reset_index(drop=True)

    summary_df = summarize_stability(stability_df)
    average_stability = float(stability_df["stability_score"].mean()) if not stability_df.empty else 0.0
    highest_stability = float(stability_df["stability_score"].max()) if not stability_df.empty else 0.0
    lowest_stability = float(stability_df["stability_score"].min()) if not stability_df.empty else 0.0

    topic_stability_path = tables_dir / "topic_stability.csv"
    stability_summary_path = tables_dir / "stability_summary.csv"
    boxplot_path = figures_dir / "topic_stability_boxplot.png"
    heatmap_path = figures_dir / "topic_stability_heatmap.png"
    overlap_path = figures_dir / "topic_overlap_matrix.png"
    network_path = figures_dir / "topic_similarity_network.png"
    report_path = reports_dir / "topic_stability_report.md"

    stability_df.to_csv(topic_stability_path, index=False)
    summary_df.to_csv(stability_summary_path, index=False)

    _save_boxplot(stability_df, boxplot_path)
    _save_heatmap(stability_df, heatmap_path)
    _save_overlap_matrix(seeded_models, overlap_path)
    _save_similarity_network(seeded_models, network_path)
    _write_report(
        report_path,
        selected_k=selected_k,
        seeds=seed_list,
        stability_df=stability_df,
        summary_df=summary_df,
        average_stability=average_stability,
        highest_stability=highest_stability,
        lowest_stability=lowest_stability,
    )

    logger.info("Topic stability analysis complete.")
    return {
        "selected_k": selected_k,
        "seeds": seed_list,
        "stability_df": stability_df,
        "summary_df": summary_df,
        "average_stability": average_stability,
        "highest_stability": highest_stability,
        "lowest_stability": lowest_stability,
        "outputs": {
            "topic_stability": topic_stability_path,
            "stability_summary": stability_summary_path,
            "boxplot": boxplot_path,
            "heatmap": heatmap_path,
            "overlap_matrix": overlap_path,
            "network": network_path,
            "report": report_path,
        },
    }
