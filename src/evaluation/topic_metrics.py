"""Topic evaluation metrics and summary exports for baseline LDA."""

from __future__ import annotations

from ast import literal_eval
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from math import isnan, pow
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from gensim import corpora
from gensim.corpora import MmCorpus
from gensim.models import CoherenceModel, LdaModel

from src.topic_modeling.dictionary import load_token_sequences


@dataclass(frozen=True)
class TopicEvaluationConfig:
    """Configuration for bounded topic evaluation."""

    random_state: int = 42
    coherence_sample_size: int = 5000
    top_words: int = 10
    representative_documents_per_topic: int = 5
    enable_cv: bool = True
    enable_npmi: bool = False
    enable_uci: bool = False
    coherence_processes: int = 1


@dataclass
class TopicEvaluationResult:
    """Container for topic evaluation outputs."""

    topic_terms: pd.DataFrame
    representative_documents: pd.DataFrame
    coherence_table: pd.DataFrame
    diversity_table: pd.DataFrame
    summary_table: pd.DataFrame
    human_readable_summary: str
    selected_k: int
    coherence_sample_size: int
    num_documents: int
    num_tokens: int
    vocabulary_size: int
    model_path: str
    dictionary_path: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_lda_artifacts(model_dir: str | Path) -> tuple[LdaModel, corpora.Dictionary, MmCorpus]:
    """Load a trained LDA model, dictionary, and corpus from disk without materializing the corpus."""

    directory = Path(model_dir)
    model = LdaModel.load(str(directory / "lda_model.gensim"))
    dictionary = corpora.Dictionary.load(str(directory / "lda_dictionary.gensim"))
    corpus = MmCorpus(str(directory / "lda_corpus.mm"))
    return model, dictionary, corpus


def load_processed_documents(
    processed_dataset_path: str | Path,
    usecols: Iterable[str] = ("id", "text", "source", "date", "tokens_lda"),
) -> pd.DataFrame:
    """Load only the columns needed for topic evaluation."""

    path = Path(processed_dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {path}")

    dataframe = pd.read_csv(path, usecols=list(usecols))
    return dataframe


def _parse_token_cell(raw_value: object) -> list[str]:
    """Parse a tokens cell safely, supporting list literals or space-delimited strings."""

    if raw_value is None or (isinstance(raw_value, float) and isnan(raw_value)):
        return []

    if isinstance(raw_value, list):
        return [str(token).strip() for token in raw_value if str(token).strip()]

    text = str(raw_value).strip()
    if not text:
        return []

    if text[0] in "[(":
        try:
            parsed = literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return [str(token).strip() for token in parsed if str(token).strip()]
        except (ValueError, SyntaxError, TypeError):
            pass

    return [token for token in text.split() if token]


@dataclass
class PreparedEvaluationData:
    """Prepared token inputs and evaluation metadata."""

    token_sequences: list[list[str]]
    sample_sequences: list[list[str]]
    parse_failures: int
    num_documents: int
    num_tokens: int
    vocabulary_size: int
    evaluation_sample_size: int


def prepare_evaluation_tokens(
    documents: pd.DataFrame,
    sample_size: int = 5000,
    random_state: int = 42,
) -> PreparedEvaluationData:
    """Parse token sequences once and create a reproducible sample for expensive metrics."""

    if "tokens_lda" not in documents.columns:
        raise KeyError("Missing required column: tokens_lda")

    token_sequences = [_parse_token_cell(value) for value in documents["tokens_lda"].tolist()]
    parse_failures = int(sum(1 for tokens in token_sequences if len(tokens) == 0))

    num_tokens = int(sum(len(tokens) for tokens in token_sequences))
    vocabulary_size = int(len({token for tokens in token_sequences for token in tokens}))
    num_documents = int(len(token_sequences))
    evaluation_sample_size = min(sample_size, num_documents)

    if num_documents <= sample_size:
        sample_sequences = token_sequences
    else:
        rng = np.random.default_rng(random_state)
        sample_indices = np.sort(rng.choice(num_documents, size=evaluation_sample_size, replace=False))
        sample_sequences = [token_sequences[index] for index in sample_indices]

    return PreparedEvaluationData(
        token_sequences=token_sequences,
        sample_sequences=sample_sequences,
        parse_failures=parse_failures,
        num_documents=num_documents,
        num_tokens=num_tokens,
        vocabulary_size=vocabulary_size,
        evaluation_sample_size=evaluation_sample_size,
    )


def _topic_diversity(topic_terms: pd.DataFrame, top_n: int = 10) -> float:
    if topic_terms.empty:
        return float("nan")
    selected = topic_terms[topic_terms["rank"].le(top_n)]
    words = selected["word"].astype(str).tolist()
    if not words:
        return float("nan")
    return len(set(words)) / len(words)


def _positive_perplexity(model: LdaModel, corpus: Iterable[list[tuple[int, int]]]) -> float:
    try:
        log_perplexity = float(model.log_perplexity(corpus))
        return float(pow(2.0, -log_perplexity))
    except Exception:
        return float("nan")


def _top_words_table(model: LdaModel, top_n: int = 10) -> pd.DataFrame:
    rows = []
    for topic_id in range(model.num_topics):
        for rank, (word, probability) in enumerate(model.show_topic(topicid=topic_id, topn=top_n), start=1):
            rows.append(
                {
                    "topic_id": topic_id,
                    "rank": rank,
                    "word": word,
                    "probability": float(probability),
                }
            )
    return pd.DataFrame(rows)


def _document_topic_distribution(
    model: LdaModel,
    corpus: Iterable[list[tuple[int, int]]],
    documents: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for index, bow_document in enumerate(corpus):
        topic_distribution = dict(model.get_document_topics(bow_document, minimum_probability=0.0))
        row = {
            "document_index": index,
            "document_id": str(documents.iloc[index]["id"]) if "id" in documents.columns else str(index),
            "source": documents.iloc[index].get("source"),
            "date": documents.iloc[index].get("date"),
            "text": documents.iloc[index].get("text"),
        }
        for topic_id in range(model.num_topics):
            row[f"topic_{topic_id}"] = float(topic_distribution.get(topic_id, 0.0))
        dominant_topic, dominant_probability = max(topic_distribution.items(), key=lambda item: item[1])
        row["dominant_topic"] = int(dominant_topic)
        row["dominant_probability"] = float(dominant_probability)
        rows.append(row)
    return pd.DataFrame(rows)


def _representative_documents(
    document_topics: pd.DataFrame,
    top_n_per_topic: int = 5,
    max_text_length: int = 220,
) -> pd.DataFrame:
    rows = []
    topic_columns = [column for column in document_topics.columns if column.startswith("topic_")]
    for topic_column in topic_columns:
        topic_id = int(topic_column.split("_", 1)[1])
        top_documents = document_topics.sort_values(topic_column, ascending=False).head(top_n_per_topic)
        for _, row in top_documents.iterrows():
            text = str(row.get("text", ""))
            if len(text) > max_text_length:
                text = text[: max_text_length - 3].rstrip() + "..."
            rows.append(
                {
                    "topic_id": int(topic_id),
                    "document_id": row.get("document_id"),
                    "topic_probability": float(row.get(topic_column, 0.0)),
                    "source": row.get("source"),
                    "date": row.get("date"),
                    "text": text,
                }
            )
    representative_documents = pd.DataFrame(rows)
    if representative_documents.empty:
        return representative_documents
    representative_documents = representative_documents.sort_values(
        ["topic_id", "topic_probability"], ascending=[True, False]
    ).groupby("topic_id", as_index=False, group_keys=False).head(top_n_per_topic)
    return representative_documents.reset_index(drop=True)


def _compute_per_topic_coherence(
    model: LdaModel,
    token_sequences: list[list[str]],
    dictionary: corpora.Dictionary,
    coherence: str,
    processes: int = 1,
) -> pd.DataFrame:
    metric_name = {
        "c_v": "coherence_cv",
        "c_npmi": "coherence_npmi",
        "c_uci": "coherence_uci",
    }.get(coherence, f"coherence_{coherence.replace('_', '')}".replace("coherence_c", "coherence_c"))
    coherence_model = CoherenceModel(
        model=model,
        texts=token_sequences,
        dictionary=dictionary,
        coherence=coherence,
        processes=processes,
    )
    topic_scores = coherence_model.get_coherence_per_topic()
    return pd.DataFrame(
        [
            {"topic_id": topic_id, metric_name: float(score)}
            for topic_id, score in enumerate(topic_scores)
        ]
    )


def _coherence_summary_table(coherence_table: pd.DataFrame, metric_column: str) -> pd.DataFrame:
    if coherence_table.empty or metric_column not in coherence_table.columns:
        return pd.DataFrame(
            [
                {"metric": f"mean_{metric_column}", "value": float("nan")},
                {"metric": f"min_{metric_column}", "value": float("nan")},
                {"metric": f"max_{metric_column}", "value": float("nan")},
                {"metric": f"std_{metric_column}", "value": float("nan")},
            ]
        )

    series = coherence_table[metric_column].astype(float)
    return pd.DataFrame(
        [
            {"metric": f"mean_{metric_column}", "value": float(series.mean())},
            {"metric": f"min_{metric_column}", "value": float(series.min())},
            {"metric": f"max_{metric_column}", "value": float(series.max())},
            {"metric": f"std_{metric_column}", "value": float(series.std(ddof=0))},
        ]
    )


def generate_topic_summary(
    topic_terms: pd.DataFrame,
    coherence_table: pd.DataFrame,
    representative_documents: pd.DataFrame,
) -> str:
    """Generate a human-readable topic summary without inventing labels."""

    if topic_terms.empty:
        return "No topics available."

    lines: list[str] = []
    for topic_id in sorted(topic_terms["topic_id"].unique()):
        topic_words = topic_terms[topic_terms["topic_id"].eq(topic_id)].sort_values("rank")
        words = ", ".join(f"{row.word} ({row.probability:.3f})" for row in topic_words.itertuples(index=False))

        coherence_value = float("nan")
        if not coherence_table.empty and f"coherence_cv" in coherence_table.columns:
            topic_coherence = coherence_table.loc[coherence_table["topic_id"].eq(topic_id), "coherence_cv"]
            if not topic_coherence.empty:
                coherence_value = float(topic_coherence.iloc[0])

        rep_docs = representative_documents[representative_documents["topic_id"].eq(topic_id)]
        lines.append(f"Topic {topic_id}")
        lines.append(f"Top words: {words}")
        lines.append(f"c_v coherence: {coherence_value:.4f}" if not isnan(coherence_value) else "c_v coherence: n/a")
        if rep_docs.empty:
            lines.append("Representative documents: none")
        else:
            for rank, row in enumerate(rep_docs.itertuples(index=False), start=1):
                lines.append(
                    f"Representative document {rank}: [{row.source}] {row.text}"
                )
        lines.append("")
    return "\n".join(lines).strip()


def evaluate_lda_topics(
    model_dir: str | Path,
    processed_dataset_path: str | Path,
    top_n_words: int = 10,
    top_n_representative_docs: int = 5,
    config: TopicEvaluationConfig | None = None,
) -> TopicEvaluationResult:
    """Evaluate a saved LDA model and build topic summary tables."""

    config = config or TopicEvaluationConfig(top_words=top_n_words, representative_documents_per_topic=top_n_representative_docs)
    model, dictionary, corpus = load_lda_artifacts(model_dir)
    documents = load_processed_documents(processed_dataset_path)
    prepared = prepare_evaluation_tokens(
        documents,
        sample_size=config.coherence_sample_size,
        random_state=config.random_state,
    )

    topic_terms = _top_words_table(model, top_n=config.top_words)
    document_topics = _document_topic_distribution(model, corpus, documents)
    representative_documents = _representative_documents(
        document_topics,
        top_n_per_topic=config.representative_documents_per_topic,
    )

    coherence_tables = []
    if config.enable_cv:
        coherence_tables.append(
            _compute_per_topic_coherence(
                model,
                prepared.sample_sequences,
                dictionary,
                coherence="c_v",
                processes=config.coherence_processes,
            )
        )
    if config.enable_npmi:
        coherence_tables.append(
            _compute_per_topic_coherence(
                model,
                prepared.sample_sequences,
                dictionary,
                coherence="c_npmi",
                processes=config.coherence_processes,
            )
        )
    if config.enable_uci:
        coherence_tables.append(
            _compute_per_topic_coherence(
                model,
                prepared.sample_sequences,
                dictionary,
                coherence="c_uci",
                processes=config.coherence_processes,
            )
        )

    if coherence_tables:
        coherence_table = coherence_tables[0]
        for extra_table in coherence_tables[1:]:
            coherence_table = coherence_table.merge(extra_table, on="topic_id", how="outer")
    else:
        coherence_table = pd.DataFrame(columns=["topic_id", "coherence_cv"])

    diversity_value = _topic_diversity(topic_terms, top_n=config.top_words)
    diversity_table = pd.DataFrame(
        [
            {
                "metric": f"diversity@{config.top_words}",
                "top_n": int(config.top_words),
                "value": float(diversity_value),
            }
        ]
    )

    topic_terms = topic_terms.merge(coherence_table, on="topic_id", how="left")
    topic_terms["representative_documents"] = topic_terms["topic_id"].map(
        lambda topic_id: "; ".join(
            representative_documents[representative_documents["topic_id"].eq(topic_id)]["text"].tolist()
        )
    )

    perplexity = _positive_perplexity(model, corpus)
    timestamp = datetime.now(timezone.utc).isoformat()
    _cv_col = next((c for c in coherence_table.columns if c.startswith("coherence_cv")), None)
    mean_cv = float(coherence_table[_cv_col].mean()) if _cv_col else float("nan")
    summary_table = pd.DataFrame(
        [
            {"metric": "selected_k", "value": int(model.num_topics)},
            {"metric": "mean_coherence_cv", "value": mean_cv},
            {"metric": "topic_diversity_at_10", "value": float(diversity_value)},
            {"metric": "perplexity", "value": float(perplexity)},
            {"metric": "num_documents", "value": int(prepared.num_documents)},
            {"metric": "num_tokens", "value": int(prepared.num_tokens)},
            {"metric": "vocabulary_size", "value": int(prepared.vocabulary_size)},
            {"metric": "coherence_sample_size", "value": int(prepared.evaluation_sample_size)},
            {"metric": "top_words", "value": int(config.top_words)},
            {"metric": "random_state", "value": int(config.random_state)},
            {"metric": "parse_failures", "value": int(prepared.parse_failures)},
            {"metric": "timestamp", "value": timestamp},
            {"metric": "model_path", "value": str(Path(model_dir) / "lda_model.gensim")},
            {"metric": "dictionary_path", "value": str(Path(model_dir) / "lda_dictionary.gensim")},
        ]
    )

    human_readable_summary = generate_topic_summary(topic_terms, coherence_table, representative_documents)
    human_readable_summary = "\n".join(
        [
            human_readable_summary,
            "",
            f"Selected K: {int(model.num_topics)}",
            f"Number of documents: {int(prepared.num_documents)}",
            f"c_v coherence (mean): {mean_cv:.4f}" if not (mean_cv != mean_cv) else "c_v coherence (mean): nan",
            f"Topic diversity@{config.top_words}: {float(diversity_value)}",
            f"Perplexity: {float(perplexity)}",
            f"Evaluation sample size: {int(prepared.evaluation_sample_size)}",
            f"Model path: {str(Path(model_dir) / 'lda_model.gensim')}",
            f"Dictionary path: {str(Path(model_dir) / 'lda_dictionary.gensim')}",
            f"Timestamp: {timestamp}",
        ]
    ).strip()
    return TopicEvaluationResult(
        topic_terms=topic_terms,
        representative_documents=representative_documents,
        coherence_table=coherence_table,
        diversity_table=diversity_table,
        summary_table=summary_table,
        human_readable_summary=human_readable_summary,
        selected_k=int(model.num_topics),
        coherence_sample_size=int(prepared.evaluation_sample_size),
        num_documents=int(prepared.num_documents),
        num_tokens=int(prepared.num_tokens),
        vocabulary_size=int(prepared.vocabulary_size),
        model_path=str(Path(model_dir) / "lda_model.gensim"),
        dictionary_path=str(Path(model_dir) / "lda_dictionary.gensim"),
    )


def save_topic_evaluation_outputs(
    result: TopicEvaluationResult,
    output_tables_dir: str | Path,
    output_metrics_dir: str | Path,
    summary_path: str | Path,
) -> dict[str, Path]:
    """Save topic evaluation tables and summary files."""

    tables_dir = Path(output_tables_dir)
    metrics_dir = Path(output_metrics_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    topic_terms_path = tables_dir / "lda_topics.csv"
    rep_docs_path = tables_dir / "topic_representative_documents.csv"
    coherence_path = metrics_dir / "topic_coherence.csv"
    diversity_path = metrics_dir / "topic_diversity.csv"
    summary_csv_path = metrics_dir / "topic_evaluation_summary.csv"
    summary_file = Path(summary_path)
    summary_file.parent.mkdir(parents=True, exist_ok=True)

    result.topic_terms[["topic_id", "rank", "word", "probability"]].to_csv(topic_terms_path, index=False)
    result.representative_documents.to_csv(rep_docs_path, index=False)
    result.coherence_table.to_csv(coherence_path, index=False)
    result.diversity_table.to_csv(diversity_path, index=False)
    result.summary_table.to_csv(summary_csv_path, index=False)
    summary_file.write_text(result.human_readable_summary, encoding="utf-8")

    return {
        "topic_terms": topic_terms_path,
        "representative_documents": rep_docs_path,
        "topic_coherence": coherence_path,
        "topic_diversity": diversity_path,
        "summary": summary_file,
        "summary_csv": summary_csv_path,
    }
