# src/config.py
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal
from dotenv import load_dotenv

import yaml
from pydantic import BaseModel, Field


class SamplingConfig(BaseModel):
    source: Path
    output: Path
    sample_size: int
    seed: int


class IngestionConfig(BaseModel):
    splitter: str
    max_tokens: int = Field(gt=0)
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)
    use_contextualized_text: bool
    merge_peers: bool



class EmbeddingConfig(BaseModel):
    model_name: str
    model: str
    sparse_model_name: str
    dimensions: int = Field(gt=0)
    batch_size: int
    max_sequence_length: int = Field(gt=0)
    upsert_batch_size: int = Field(gt=0)
    recreate_collection: bool
    dense_vector_name: str
    sparse_vector_name: str

class QueryTransformationConfig(BaseModel):
    strategy: Literal["rewrite","multi_query","hyde"]

class HybridRetrieverConfig(BaseModel):
    prefetch_limit: int = Field(gt=0)
    rrf_limit: int = Field(gt=0)

class CrossEncoderRerankerConfig(BaseModel):
    top_k: int = Field(gt=0)

class RetrievalConfig(BaseModel):
    query_transformation: QueryTransformationConfig
    hybrid_retriever: HybridRetrieverConfig
    cross_encoder_reranker: CrossEncoderRerankerConfig
    strategy: Literal["vector", "bm25", "hybrid"]
    alpha: float = Field(ge=0.0, le=1.0)
    top_k: int = Field(gt=0)
    reranker: str | None = None
    rerank_top_n: int = Field(gt=0)


class GenerationConfig(BaseModel):
    model: str
    temperature: float = Field(ge=0.0, le=2.0)
    max_tokens: int = Field(gt=0)
    prompt_file: Path


class AppConfig(BaseModel):
    sampling: SamplingConfig
    ingestion: IngestionConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    generation: GenerationConfig
    root_dir: Path


@lru_cache
def get_config(config_path: str | Path | None = None) -> AppConfig:
    load_dotenv()  # automatically finds and loads .env
    ROOT_DIR = Path(os.environ["ROOT_DIR"])
    path = Path(config_path or os.getenv("CONFIG_PATH", ROOT_DIR/"config/base.yaml"))
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f)
    raw_data["root_dir"] = ROOT_DIR
    return AppConfig(**raw_data)