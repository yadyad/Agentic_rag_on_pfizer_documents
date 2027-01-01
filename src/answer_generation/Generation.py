import asyncio
import json
import os
import time
from typing import List, Any

from dotenv import load_dotenv
from qdrant_client import QdrantClient

from config.base_config import get_config
from src.answer_generation.grok_service import LLM

from src.retrieval.cross_encoder_reranker import CrossEncoderReranker
from src.retrieval.hybrid_retriever import HybridRetrieverConfig, QdrantHybridRetriever, TransformationResult
from src.retrieval.retrieve import RetrievalPipeline, transform_query
from src.retrieval.run_retrieve import SentenceTransformerDense, FastEmbedSparse, FastEmbedReranker
from src.dto.rag_results_dto import RagResultsTextDTO

def create_rag_results_dto(chunks: List[Any]) -> List[RagResultsTextDTO]:
    result_dtos = []
    for chunk in chunks:
        dto = RagResultsTextDTO(chunk)
        result_dtos.append(dto)
    return result_dtos


def prepare_context(result_dtos: List[RagResultsTextDTO]) -> str:
    context = ""

    for chunk in result_dtos:
        document_name = chunk.document_name
        heading = ",".join(chunk.headings)
        pages = ",".join(map(str,chunk.page_numbers))
        context += f"""
        Document Name: {document_name}
        Headings: {heading}
        Pages: {pages}
        content: {chunk.raw_text}
        """
    return context



class Generator:
    def __init__(self) -> None:
        load_dotenv()
        self.cfg = get_config()
        pass
    def fetch_information(self,query :str):
        start_time = time.perf_counter()
        cfg = self.cfg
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
        end_time = time.perf_counter()
        print(f"Time Generation: {end_time - start_time}")
        return create_rag_results_dto(result.chunks)

    def generate_answer(self, query, retrieved_results):

        context = prepare_context(retrieved_results)

        system_prompt = """
        You are an AI assistant specialized in answering
        questions based on retrieved legal and FDA documents.

        Follow these instructions:

        1. Answer using only the provided context.
        2. Do not introduce unsupported information.
        3. If the answer is not available in the context,
           explicitly state that.
        4. Provide citations for factual statements.
        5. Citations must include document name and page numbers.
        6. Do not fabricate citations.
        """

        user_prompt = f"""
        Retrieved Context:
        {context}

        User Question:
        {query}

        Provide a comprehensive answer with citations.
        """
        grok = LLM()
        client = grok.client
        response = client.chat.completions.create(
            model=self.cfg.generation.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=0.1
        )

        return response.choices[0].message.content

    def get_answer(self,query):
        retrieved_results = self.fetch_information(query)
        return self.generate_answer(query, retrieved_results)

