"""Semantic topic labeling using sentence-transformer embeddings.

Methodology
-----------
1. For each LDA topic, the top-N words are joined into a single phrase.
2. Both the topic phrase and each candidate label are encoded with a
   sentence-transformer model (default: all-MiniLM-L6-v2).
3. Cosine similarity is computed between the topic embedding and every
   candidate label embedding.
4. The candidate with the highest cosine similarity is selected as the
   automatic label; the similarity score is stored as the confidence.

This approach is reproducible and does not fabricate labels — every label
and confidence score is derived directly from the embedding geometry.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default candidate labels for online education research
# ---------------------------------------------------------------------------
DEFAULT_CANDIDATE_LABELS: list[str] = [
    "Assessment",
    "Programming",
    "Machine Learning",
    "Student Engagement",
    "Online Learning",
    "Assignments",
    "Examinations",
    "Teaching",
    "Learning Analytics",
    "Educational Technology",
    "Discussion Forums",
    "Course Design",
    "Evaluation",
    "Feedback",
    "Academic Performance",
    "Video Lectures",
    "Course Structure",
    "Platform Usability",
    "Peer Interaction",
    "Self-paced Learning",
]

PREFERRED_MODEL = "all-MiniLM-L6-v2"
FALLBACK_MODEL  = "paraphrase-MiniLM-L3-v2"


@dataclass(frozen=True)
class LabelingConfig:
    """Configuration for semantic topic labeling."""

    embedding_model: str = PREFERRED_MODEL
    candidate_labels: list[str] = field(default_factory=lambda: list(DEFAULT_CANDIDATE_LABELS))
    top_words: int = 10
    random_state: int = 42


@dataclass
class TopicLabelResult:
    """Result container for a single topic's labeling output."""

    topic_id: int
    top_words: str          # space-separated phrase used for embedding
    automatic_label: str
    confidence_score: float  # cosine similarity in [0, 1]
    all_scores: dict[str, float]  # label -> cosine similarity


class SemanticLabeler:
    """Assigns semantic labels to LDA topics via cosine similarity.

    Parameters
    ----------
    config : LabelingConfig
        Labeling configuration including model name and candidate labels.
    """

    def __init__(self, config: LabelingConfig | None = None) -> None:
        self.config = config or LabelingConfig()
        self._model = None
        self._model_name_used: str = ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_model(self) -> str:
        """Load the sentence-transformer model; return the model name used."""
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            self._model = SentenceTransformer(self.config.embedding_model)
            self._model_name_used = self.config.embedding_model
            logger.info("Loaded embedding model: %s", self._model_name_used)
        except Exception as primary_exc:
            logger.warning(
                "Could not load %s (%s). Trying fallback %s.",
                self.config.embedding_model, primary_exc, FALLBACK_MODEL,
            )
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
                self._model = SentenceTransformer(FALLBACK_MODEL)
                self._model_name_used = FALLBACK_MODEL
                logger.info("Loaded fallback embedding model: %s", self._model_name_used)
            except Exception as fallback_exc:
                raise RuntimeError(
                    f"Could not load any sentence-transformer model. "
                    f"Primary error: {primary_exc}. "
                    f"Fallback error: {fallback_exc}"
                ) from fallback_exc
        return self._model_name_used

    def label_topics(self, topic_phrases: dict[int, str]) -> list[TopicLabelResult]:
        """Assign a label to each topic phrase.

        Parameters
        ----------
        topic_phrases : dict[int, str]
            Mapping of topic_id -> space-separated top-word phrase.

        Returns
        -------
        list[TopicLabelResult]
            One result per topic, sorted by topic_id.
        """
        if self._model is None:
            self.load_model()

        candidates = self.config.candidate_labels
        candidate_embeddings = self._encode(candidates)  # (n_labels, dim)

        results: list[TopicLabelResult] = []
        for topic_id in sorted(topic_phrases.keys()):
            phrase = topic_phrases[topic_id]
            topic_emb = self._encode([phrase])  # (1, dim)
            scores = self._cosine_similarity(topic_emb, candidate_embeddings)  # (n_labels,)

            score_dict = {label: float(score) for label, score in zip(candidates, scores)}
            best_idx = int(np.argmax(scores))
            best_label = candidates[best_idx]
            best_score = float(scores[best_idx])

            results.append(TopicLabelResult(
                topic_id=topic_id,
                top_words=phrase,
                automatic_label=best_label,
                confidence_score=best_score,
                all_scores=score_dict,
            ))
            logger.debug(
                "Topic %d → '%s' (confidence=%.4f)", topic_id, best_label, best_score
            )

        return results

    @property
    def model_name(self) -> str:
        """Return the name of the loaded model."""
        return self._model_name_used

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into L2-normalised embeddings."""
        embeddings = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return embeddings / norms

    @staticmethod
    def _cosine_similarity(query: np.ndarray, keys: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between one query vector and N key vectors.

        Both inputs are assumed to be L2-normalised, so dot product == cosine sim.
        """
        return (query @ keys.T).flatten()
