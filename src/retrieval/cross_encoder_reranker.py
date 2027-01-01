from __future__ import annotations

import logging
import time
from typing import Optional, Protocol, Sequence

from src.retrieval.hybrid_retriever import RetrievedChunk

logger = logging.getLogger(__name__)


class RerankerModel(Protocol):
    """Returns scores aligned by index with `documents`."""
    def score(self, query: str, documents: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """
    Scores (original_query, candidate.text) pairs with a cross-encoder.
    Falls back cleanly to Stage 1 RRF ordering if the reranker fails.
    """

    def __init__(
        self,
        model: RerankerModel,
        top_k: int = 8,
        min_score: Optional[float] = None,
    ) -> None:
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        self._model = model
        self._top_k = top_k
        self._min_score = min_score

    def rerank(
        self,
        original_query: str,
        candidates: Sequence[RetrievedChunk],
    ) -> tuple[list[RetrievedChunk], bool, Optional[str]]:
        start_time = time.perf_counter()
        if not candidates:
            return [], False, None

        try:
            documents = [c.text for c in candidates]
            score_start = time.perf_counter()
            scores = self._model.score(original_query, documents)
            score_end = time.perf_counter()
            print("Time Crossencoder Scoring", score_end - score_start)

            if len(scores) != len(candidates):
                raise RuntimeError(
                    f"Reranker returned {len(scores)} scores for {len(candidates)} candidates."
                )

            reranked = [
                RetrievedChunk(
                    point_id=chunk.point_id,
                    text=chunk.text,
                    score=float(score),
                    payload=chunk.payload,
                    stage="reranked",
                )
                for chunk, score in zip(candidates, scores)
                if self._min_score is None or float(score) >= self._min_score
            ]
            reranked.sort(key=lambda c: c.score, reverse=True)
            end_time = time.perf_counter()
            print("Time Reranked: ", end_time - start_time)
            return reranked[: self._top_k], False, None

        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            logger.exception("Cross-encoder reranking failed; falling back to RRF order.")
            return list(candidates[: self._top_k]), True, error_msg