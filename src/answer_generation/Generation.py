import asyncio
import json
import os
from typing import List, Any

from dotenv import load_dotenv
from qdrant_client import QdrantClient

from config.base_config import get_config

from src.Retreival.cross_encoder_reranker import CrossEncoderReranker
from src.Retreival.hybrid_retriever import HybridRetrieverConfig, QdrantHybridRetriever, TransformationResult
from src.Retreival.retrieve import RetrievalPipeline, transform_query
from src.Retreival.run_retrieve import SentenceTransformerDense, FastEmbedSparse, FastEmbedReranker
from src.DTO.RagResultsDTO import RagResultsTextDTO

def create_rag_results_dto(chunks: List[Any]) -> List[RagResultsTextDTO]:
    result_dtos = []
    for chunk in chunks:
        dto = RagResultsTextDTO(chunk)
        result_dtos.append(dto)
    return result_dtos

class Generator:
    def __init__(self) -> None:
        load_dotenv()
        pass
    def fetch_information(self,query :str):

        cfg = get_config()
        ROOT = cfg.root_dir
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
        # transformation = asyncio.run(
        #     transform_query(query, cfg.retrieval.query_transformation.strategy)
        # )
        transformation =  TransformationResult(
                original_query=query,
                strategy=cfg.retrieval.query_transformation.strategy,
                transformed_queries=[query],
                used_fallback=False,
                latency_ms=0,
                error="trial",
                metadata={"count": 2},
            )
        result = pipeline.run(transformation=transformation, query_filter=None)

        return create_rag_results_dto(result.chunks)

g = Generator()
res = g.fetch_information("What is Suzann Burk's role at the FDA, and what is the maximum monthly page-processing rate ALFOI states it can commit to for the Plaintiff's FOIA request without diverting resources?")