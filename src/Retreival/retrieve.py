
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional
from typing import Union, Sequence

from groq.types.chat import ChatCompletionMessageParam, ChatCompletionSystemMessageParam, ChatCompletionUserMessageParam
from qdrant_client import models

from config.base_config import get_config
from src.Retreival.cross_encoder_reranker import CrossEncoderReranker
from src.Retreival.hybrid_retriever import (
    QdrantHybridRetriever,
    RetrievedChunk,
    TransformationResult,
)
from src.Retreival.query_transformation import QueryTransformer, TransformationType, TransformationResult
import os
from groq import AsyncGroq


async def transform_query(
    query: str,
    transformation_type: Union[TransformationType, str],
    *,
    conversation_history: Optional[Sequence[dict[str, str]]] = None,
    model: str = "openai/gpt-oss-120b",
    timeout: float = 15.0,
) -> TransformationResult:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set.")

    async with AsyncGroq(api_key=api_key, timeout=timeout) as aclient:

        async def groq_adapter(system_prompt: str, user_prompt: str) -> str:
            response = await aclient.chat.completions.create(
                model=model,
                messages  = [
                ChatCompletionSystemMessageParam(role="system", content=system_prompt),
                ChatCompletionUserMessageParam(role="user", content=user_prompt),
                ],
                temperature=0.2,
            )
            return response.choices[0].message.content or ""

        transformer = QueryTransformer(llm_fn=groq_adapter)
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
        transformation: TransformationResult,
        query_filter: Optional[models.Filter] = None,
    ):
        print("#################running retrieve#####################")
        t0 = time.perf_counter()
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

