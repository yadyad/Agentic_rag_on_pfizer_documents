from __future__ import annotations

import asyncio
import json
import os
import statistics
from typing import Sequence

import mlflow
from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from config.base_config import get_config
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker
from src.retrieval.hybrid_retriever import (
    HybridRetrieverConfig,
    QdrantHybridRetriever,
    SparseVectorData,
)
from src.retrieval.retrieve import RetrievalPipeline, transform_query


class SentenceTransformerDense:
    """Matches DocumentEmbedder's exact model, max_seq_length, and normalization."""

    def __init__(
            self,
            model_name: str = "BAAI/bge-small-en-v1.5",
            max_sequence_length: int = 512,
    ) -> None:
        self._model = SentenceTransformer(model_name)
        self._model.max_seq_length = min(
            max_sequence_length,
            self._model.max_seq_length,
        )
        print("Model loaded from:", self._model._model_card_vars)

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]


class FastEmbedSparse:
    def __init__(self, model_name: str = "Qdrant/bm25") -> None:
        self._model = SparseTextEmbedding(model_name=model_name)

    def embed_queries(self, texts: Sequence[str]) -> list[SparseVectorData]:
        return [
            SparseVectorData(
                indices=vec.indices.tolist(),
                values=vec.values.tolist(),
            )
            for vec in self._model.embed(list(texts))
        ]


class FastEmbedReranker:
    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        self._model = TextCrossEncoder(model_name=model_name)

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, list(documents))]


def trial() -> None:
    print("########################running run retrieve ##########################")
    load_dotenv()
    cfg = get_config()
    ROOT = cfg.root_dir
    json_path = ROOT / "test/RAG_test/ground_truth.json"
    with open(json_path) as f:
        ground_truth = json.load(f)
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("pfizer_rag_retrieval")
    client = QdrantClient(host="localhost", port=6333, timeout=10)
    collection_name = os.getenv("QDRANT_COLLECTION", "pfizer_documents")

    dense_embedder = SentenceTransformerDense(
        model_name=cfg.embedding.model,
        max_sequence_length=cfg.embedding.max_sequence_length,
    )
    sparse_embedder = FastEmbedSparse(model_name=cfg.embedding.sparse_model_name)
    reranker_model = FastEmbedReranker()

    config = HybridRetrieverConfig(
        collection_name=collection_name,
        dense_vector_name=cfg.embedding.dense_vector_name,
        sparse_vector_name=cfg.embedding.sparse_vector_name,
        text_payload_key="text",
        prefetch_limit=cfg.retrieval.hybrid_retriever.prefetch_limit,
        rrf_limit=cfg.retrieval.hybrid_retriever.rrf_limit,
        require_filter=False,  # Set True once you pass a metadata/RBAC Filter
    )

    retriever = QdrantHybridRetriever(client, dense_embedder, sparse_embedder, config)
    reranker = CrossEncoderReranker(model=reranker_model, top_k=cfg.retrieval.cross_encoder_reranker.top_k)
    pipeline = RetrievalPipeline(retriever=retriever, reranker=reranker)

    # for query in ground_truth:
    #     transformation = asyncio.run(transform_query(query["question"], cfg.retrieval.query_transformation.strategy))
    #     result = pipeline.run(transformation=transformation, query_filter=None)
    print("starting")
    with mlflow.start_run(run_name=f"eval_{cfg.retrieval.query_transformation.strategy}_{len(ground_truth)}q"):
        # 1. Log pipeline config once for this entire benchmark run
        mlflow.log_params({
            "query_strategy": cfg.retrieval.query_transformation.strategy,
            "num_queries": len(ground_truth),
            "embedding_model": cfg.embedding.model,
            "prefetch_limit": cfg.retrieval.hybrid_retriever.prefetch_limit,
            "rrf_limit": cfg.retrieval.hybrid_retriever.rrf_limit,
            "rrf_k": 60,
            "rerank_top_k": cfg.retrieval.cross_encoder_reranker.top_k
        })

        records = []
        stage1_latencies = []
        stage2_latencies = []
        total_latencies = []
        transform_fallbacks = 0
        rerank_fallbacks = 0

        # 2. Run your loop and collect per-query telemetry
        for idx, query in enumerate(ground_truth[:3]):
            transformation = asyncio.run(
                transform_query(query["question"], cfg.retrieval.query_transformation.strategy)
            )
            result = pipeline.run(transformation=transformation, query_filter=None)

            stage1_latencies.append(result.stage1_latency_ms)
            stage2_latencies.append(result.stage2_latency_ms)
            total_latencies.append(result.total_latency_ms)
            transform_fallbacks += int(transformation.used_fallback)
            rerank_fallbacks += int(result.used_rerank_fallback)

            records.append({
                "query_idx": idx,
                "question": query["question"],
                "transformed_queries": transformation.transformed_queries,
                "transform_fallback": transformation.used_fallback,
                "rerank_fallback": result.used_rerank_fallback,
                "total_latency_ms": result.total_latency_ms,
                "retrieved_chunk_ids": [c.payload.get("chunk_id") for c in result.chunks],
                "top_score": result.chunks[0].score if result.chunks else 0.0,
            })

        # 3. Log aggregate metrics (chartable & comparable across runs in MLflow UI)
        total_q = max(len(ground_truth), 1)
        mlflow.log_metrics({
            "avg_stage1_latency_ms": round(statistics.mean(stage1_latencies), 2),
            "avg_stage2_latency_ms": round(statistics.mean(stage2_latencies), 2),
            "avg_total_latency_ms": round(statistics.mean(total_latencies), 2),
            "transform_fallback_rate": round(transform_fallbacks / total_q, 4),
            "rerank_fallback_rate": round(rerank_fallbacks / total_q, 4),
        })

        # 4. Log per-query breakdown as an inspectable table/JSON artifact
        mlflow.log_dict({"results": records}, artifact_file="per_query_results.json")