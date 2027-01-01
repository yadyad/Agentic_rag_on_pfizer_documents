from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Protocol, Sequence

from qdrant_client import QdrantClient, models

TransformationType = Literal["rewrite", "multi_query", "hyde"]


@dataclass
class TransformationResult:
    original_query: str
    strategy: TransformationType
    transformed_queries: list[str]
    used_fallback: bool
    latency_ms: float
    error: Optional[str]
    metadata: dict[str, Any] = field(default_factory=dict)



@dataclass(frozen=True)
class SparseVectorData:
    indices: list[int]
    values: list[float]


@dataclass(frozen=True)
class RetrievedChunk:
    point_id: str | int
    text: str
    score: float
    payload: dict[str, Any]
    stage: Literal["hybrid_rrf", "reranked"]


class DenseEmbedder(Protocol):
    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]: ...


class SparseEmbedder(Protocol):
    def embed_queries(self, texts: Sequence[str]) -> list[SparseVectorData]: ...


@dataclass(frozen=True)
class HybridRetrieverConfig:
    collection_name: str
    dense_vector_name: str = "dense"
    sparse_vector_name: str = "sparse"
    text_payload_key: str = "text"
    prefetch_limit: int = 100
    rrf_limit: int = 40
    rrf_k: int = 60
    hnsw_ef: int = 128
    require_filter: bool = True

    def __post_init__(self) -> None:
        if self.prefetch_limit < self.rrf_limit:
            raise ValueError(
                f"prefetch_limit ({self.prefetch_limit}) must be >= rrf_limit ({self.rrf_limit})"
            )
        if self.rrf_k <= 0:
            raise ValueError(f"rrf_k must be positive, got {self.rrf_k}")


class QdrantHybridRetriever:
    """
    Executes Stage 1 (Hybrid Search + Metadata Filtering) and Stage 2 (Qdrant-native RRF).
    Handles multi_query fan-out and HyDE dense/sparse routing automatically.
    """

    def __init__(
        self,
        client: QdrantClient,
        dense_embedder: DenseEmbedder,
        sparse_embedder: SparseEmbedder,
        config: HybridRetrieverConfig,
    ) -> None:
        self._client = client
        self._dense_embedder = dense_embedder
        self._sparse_embedder = sparse_embedder
        self._config = config

    def _select_branch_queries(
        self, transformation: TransformationResult
    ) -> tuple[list[str], list[str]]:
        if not transformation.transformed_queries:
            raise ValueError("TransformationResult.transformed_queries cannot be empty.")

        dense_queries = transformation.transformed_queries
        if transformation.strategy == "hyde":
            sparse_queries = [transformation.original_query]
        else:
            sparse_queries = transformation.transformed_queries

        return dense_queries, sparse_queries

    def retrieve(
        self,
        transformation: TransformationResult,
        query_filter: Optional[models.Filter] = None,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        start_time = time.perf_counter()
        if self._config.require_filter and query_filter is None:
            raise ValueError(
                "query_filter is required when require_filter=True (RBAC/tenant guard)."
            )

        dense_queries, sparse_queries = self._select_branch_queries(transformation)

        dense_vectors = self._dense_embedder.embed_queries(dense_queries)
        sparse_vectors = self._sparse_embedder.embed_queries(sparse_queries)

        if len(dense_vectors) != len(dense_queries):
            raise RuntimeError(
                f"Dense embedder returned {len(dense_vectors)} vectors for {len(dense_queries)} queries."
            )
        if len(sparse_vectors) != len(sparse_queries):
            raise RuntimeError(
                f"Sparse embedder returned {len(sparse_vectors)} vectors for {len(sparse_queries)} queries."
            )

        prefetches: list[models.Prefetch] = []

        for d_vec in dense_vectors:
            prefetches.append(
                models.Prefetch(
                    query=d_vec,
                    using=self._config.dense_vector_name,
                    filter=query_filter,
                    limit=self._config.prefetch_limit,
                    params=models.SearchParams(hnsw_ef=self._config.hnsw_ef),
                )
            )

        for s_vec in sparse_vectors:
            if not s_vec.indices:
                continue
            prefetches.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=s_vec.indices,
                        values=s_vec.values,
                    ),
                    using=self._config.sparse_vector_name,
                    filter=query_filter,
                    limit=self._config.prefetch_limit,
                )
            )

        if not prefetches:
            raise RuntimeError("No valid dense or sparse prefetches could be constructed.")

        response = self._client.query_points(
            collection_name=self._config.collection_name,
            prefetch=prefetches,
            query=models.RrfQuery(rrf=models.Rrf(k=self._config.rrf_k)),
            limit=self._config.rrf_limit,
            with_payload=True,
        )

        chunks: list[RetrievedChunk] = []
        dropped_empty = 0

        for point in response.points:
            payload = point.payload or {}
            raw_text = payload.get(self._config.text_payload_key)
            if not isinstance(raw_text, str) or not raw_text.strip():
                dropped_empty += 1
                continue

            chunks.append(
                RetrievedChunk(
                    point_id=point.id,
                    text=raw_text,
                    score=float(point.score),
                    payload=payload,
                    stage="hybrid_rrf",
                )
            )

        meta = {
            "dense_branch_count": len(dense_vectors),
            "sparse_branch_count": sum(1 for v in sparse_vectors if v.indices),
            "raw_candidates_returned": len(response.points),
            "dropped_empty_payloads": dropped_empty,
        }
        end_time = time.perf_counter()
        print(f"Time Retrieval {end_time - start_time} seconds.")
        return chunks, meta