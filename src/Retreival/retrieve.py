from __future__ import annotations

from typing import Union, Optional, Sequence
from query_transformation import QueryTransformer, TransformationType, TransformationResult
import asyncio
from google import genai
from google.genai import types
from config.base_config import get_config

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from qdrant_client import models

from hybrid_retriever import (
    QdrantHybridRetriever,
    RetrievedChunk,
    TransformationResult,
)
from reranker import CrossEncoderReranker



async def transform_query(query: str,
                          transformation_type: Union[TransformationType, str],
                          *,
                          conversation_history: Optional[Sequence[dict[str, str]]] = None,
                          model: str = "gemini-3.5-flash",
                          ) -> TransformationResult:
    async with genai.Client().aio as aclient:

        async def gemini_adapter(system_prompt: str, user_prompt: str) -> str:
            response = await aclient.models.generate_content(
                model=model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.2,
                ),
            )
            return response.text or ""

        transformer = QueryTransformer(llm_fn=gemini_adapter)
        return await transformer.transform(
            query,
            transformation_type,
            conversation_history=conversation_history,
        )




@dataclass(frozen=True)
class RetrievalResult:
    original_query: str
    chunks: list[RetrievedChunk]
    used_rerank_fallback: bool
    rerank_error: Optional[str]
    stage1_latency_ms: float
    stage2_latency_ms: float
    total_latency_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


class RetrievalPipeline:
    """End-to-end reusable orchestrator consuming TransformationResult."""

    def __init__(
        self,
        retriever: QdrantHybridRetriever,
        reranker: CrossEncoderReranker,
    ) -> None:
        self._retriever = retriever
        self._reranker = reranker
        self.cfg = get_config()

    def run(
        self,
        query: str,
        query_filter: Optional[models.Filter] = None,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        transformation = asyncio.run(transform_query(query,self.cfg.retrieval.query_transformation.strategy))
        candidates, stage1_meta = self._retriever.retrieve(
            transformation=transformation,
            query_filter=query_filter,
        )
        t1 = time.perf_counter()

        final_chunks, used_fallback, rerank_error = self._reranker.rerank(
            original_query=transformation.original_query,
            candidates=candidates,
        )
        t2 = time.perf_counter()

        return RetrievalResult(
            original_query=transformation.original_query,
            chunks=final_chunks,
            used_rerank_fallback=used_fallback,
            rerank_error=rerank_error,
            stage1_latency_ms=round((t1 - t0) * 1000, 2),
            stage2_latency_ms=round((t2 - t1) * 1000, 2),
            total_latency_ms=round((t2 - t0) * 1000, 2),
            metadata={
                "strategy": transformation.strategy,
                "query_transform_fallback": transformation.used_fallback,
                **stage1_meta,
                "final_chunk_count": len(final_chunks),
            },
        )
