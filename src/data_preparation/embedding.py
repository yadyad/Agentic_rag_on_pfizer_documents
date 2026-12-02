
"""
document_embedder.py

Create embeddings from chunked Docling documents and store them in a
persistent local Qdrant collection.

Input:
    src/chunked_documents/all_chunks.jsonl

Output:
    src/vectorstore/              Persistent Qdrant database
    src/embedded_documents/
        embedding_summary.json
        embedding.log

Each Qdrant point stores:
    - A vector embedding
    - The original chunk text
    - Document and chunk identifiers
    - Page numbers, headings, captions, and source references
    - Other available chunk metadata

Install:
    pip install -U sentence-transformers qdrant-client
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from dotenv import load_dotenv

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from config.base_config import get_config
from fastembed import SparseTextEmbedding



class DocumentEmbedder:
    """Embed JSONL chunks and persist them in a local Qdrant collection."""

    def __init__(
        self,
        input_file: str | Path,
        qdrant_path: str | Path,
        model_name: str = "BAAI/bge-small-en-v1.5",
        sparse_model_name: str = "Qdrant/bm25",
        collection_name: str = "pfizer_documents",
        log_dir: str | Path | None = None,
        batch_size: int = 32,
        max_sequence_length: int = 512,
        upsert_batch_size: int = 64,
        recreate_collection: bool = False,
        dense_vector_name: str = "dense",
        sparse_vector_name: str = "sparse",
    ) -> None:
        self.input_file = Path(input_file)
        self.qdrant_path = Path(qdrant_path)
        self.model_name = model_name
        self.sparse_model_name = sparse_model_name
        self.collection_name = collection_name
        self.batch_size = batch_size
        self.upsert_batch_size = upsert_batch_size
        self.recreate_collection = recreate_collection
        self.dense_vector_name = dense_vector_name
        self.sparse_vector_name = sparse_vector_name

        self.log_dir = Path(log_dir) if log_dir else self.qdrant_path.parent / (
            "embedded_documents"
        )
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.qdrant_path.parent.mkdir(parents=True, exist_ok=True)

        self.logger = self._configure_logger()

        if not self.input_file.exists():
            raise FileNotFoundError(
                f"Chunk JSONL file not found: {self.input_file}"
            )

        if batch_size < 1 or upsert_batch_size < 1:
            raise ValueError("Batch sizes must be greater than zero.")

        self.logger.info("Loading embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name)
        self.sparse_model = SparseTextEmbedding(model_name=self.sparse_model_name)

        # Keep the model's supported context length within the requested limit.
        self.model.max_seq_length = min(
            max_sequence_length,
            self.model.max_seq_length,
        )
        self.vector_size = self.model.get_embedding_dimension()

        if not self.vector_size:
            raise ValueError("Could not determine embedding dimension.")

        # Local Qdrant persists data on disk and reloads it on subsequent runs.
        self.client = QdrantClient(host="localhost", port=6333)

        self.logger.info(
            "Embedder initialized. Model=%s, dimensions=%s, Qdrant=%s",
            self.model_name,
            self.vector_size,
            self.qdrant_path,
        )

    def _configure_logger(self) -> logging.Logger:
        """Create a file and console logger without duplicate handlers."""
        logger = logging.getLogger(
            f"DocumentEmbedder.{self.qdrant_path.resolve()}"
        )
        logger.setLevel(logging.INFO)
        logger.propagate = False

        if not logger.handlers:
            formatter = logging.Formatter(
                "%(asctime)s | %(levelname)s | %(message)s"
            )

            file_handler = logging.FileHandler(
                self.log_dir / "embedding.log",
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)

            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)

            logger.addHandler(file_handler)
            logger.addHandler(console_handler)

        return logger

    @staticmethod
    def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
        """Read valid JSON objects from a JSONL file, one line at a time."""
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_number} of {path}"
                    ) from exc

                if not isinstance(record, dict):
                    raise ValueError(
                        f"Expected a JSON object on line {line_number}."
                    )

                yield record

    @staticmethod
    def _first_text(
        record: dict[str, Any],
        keys: tuple[str, ...],
    ) -> str:
        """Select the first non-empty text field available in a chunk."""
        for key in keys:
            value = record.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    @staticmethod
    def _to_payload_value(value: Any) -> Any:
        """Convert metadata into values supported by Qdrant payloads."""
        if value is None or isinstance(value, (str, bool, int, float)):
            return value

        if isinstance(value, Path):
            return str(value)

        if isinstance(value, (list, tuple)):
            # Avoid nested objects in payloads, while preserving useful metadata.
            converted = [
                DocumentEmbedder._to_payload_value(item)
                for item in value
            ]
            return converted

        if isinstance(value, dict):
            return {
                str(key): DocumentEmbedder._to_payload_value(item)
                for key, item in value.items()
                if item is not None
            }

        return str(value)

    def _prepare_payload(
        self,
        record: dict[str, Any],
        text: str,
        chunk_id: str,
    ) -> dict[str, Any]:
        """Preserve original metadata and ensure searchable text is available."""
        payload = {
            key: self._to_payload_value(value)
            for key, value in record.items()
            if value is not None
        }

        # Store the exact text that was embedded, so retrieved text matches
        # the vector's input.
        payload["text"] = text
        payload["chunk_id"] = chunk_id
        payload["embedding_model"] = self.model_name

        # Qdrant requires JSON-compatible payload values.
        return payload

    def _ensure_collection(self) -> None:
        """Create the collection, or validate an existing collection."""
        exists = self.client.collection_exists(self.collection_name)

        if exists and self.recreate_collection:
            self.logger.warning(
                "Deleting existing collection '%s' because "
                "recreate_collection=True.",
                self.collection_name,
            )
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    self.dense_vector_name: models.VectorParams(
                        size=self.vector_size,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    self.sparse_vector_name: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,  # Required for BM25 server-side IDF
                    )
                },
            )
            self.logger.info(
                "Created hybrid Qdrant collection '%s'.",
                self.collection_name,
            )
            return

            # Validate existing collection has the expected named dense + sparse vectors
        collection_info = self.client.get_collection(self.collection_name)
        vector_config = collection_info.config.params.vectors
        sparse_config = collection_info.config.params.sparse_vectors or {}

        if not isinstance(vector_config, dict) or self.dense_vector_name not in vector_config:
            raise ValueError(
                f"Collection '{self.collection_name}' is missing named dense vector "
                f"'{self.dense_vector_name}'. Run with recreate_collection=True."
            )

        if self.sparse_vector_name not in sparse_config:
            raise ValueError(
                f"Collection '{self.collection_name}' is missing sparse vector "
                f"'{self.sparse_vector_name}'. Run with recreate_collection=True."
            )

        existing_size = vector_config[self.dense_vector_name].size
        if existing_size != self.vector_size:
            raise ValueError(
                f"Collection '{self.collection_name}' has vector size "
                f"{existing_size}, but model '{self.model_name}' produces "
                f"{self.vector_size}."
            )

        self.logger.info(
            "Using existing collection '%s'.",
            self.collection_name,
        )

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        """Convert a chunk identifier into a deterministic UUID.

        Qdrant point IDs must be unsigned integers or UUIDs. A UUID derived
        from the chunk ID makes rerunning the pipeline update the same point
        instead of inserting duplicate points, provided chunk IDs are stable.
        """
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

    def run(self) -> dict[str, Any]:
        """Embed chunks and upsert their vectors and payloads into Qdrant."""
        started_at = datetime.now(timezone.utc).isoformat()
        self._ensure_collection()

        total_read = 0
        total_embedded = 0
        total_upserted = 0
        skipped_empty = 0
        seen_ids: set[str] = set()

        records_batch: list[dict[str, Any]] = []
        texts_batch: list[str] = []
        payloads_batch: list[dict[str, Any]] = []
        ids_batch: list[str] = []

        def flush_batch() -> None:
            nonlocal total_embedded, total_upserted

            if not records_batch:
                return

            # Normalize vectors for cosine similarity retrieval.
            vectors = self.model.encode(
                texts_batch,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=True,
            )

            # Generate BM25 sparse vectors for the same batch
            sparse_vectors = list(self.sparse_model.embed(texts_batch))

            points = [
                models.PointStruct(
                    id=point_id,
                    vector={
                        self.dense_vector_name: vector.tolist(),
                        self.sparse_vector_name: models.SparseVector(
                            indices=s_vec.indices.tolist(),
                            values=s_vec.values.tolist(),
                        ),
                    },
                    payload=payload,
                )
                for point_id, vector, s_vec, payload in zip(
                    ids_batch,
                    vectors,
                    sparse_vectors,
                    payloads_batch,
                )
            ]

            # Upsert in manageable batches. Stable IDs make retries safe.
            for start in range(0, len(points), self.upsert_batch_size):
                point_batch = points[
                    start : start + self.upsert_batch_size
                ]
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=point_batch,
                    wait=True,
                )
                total_upserted += len(point_batch)

            total_embedded += len(texts_batch)
            self.logger.info(
                "Progress: read=%d, embedded=%d, upserted=%d",
                total_read,
                total_embedded,
                total_upserted,
            )

            records_batch.clear()
            texts_batch.clear()
            payloads_batch.clear()
            ids_batch.clear()

        self.logger.info("Starting chunk processing: %s", self.input_file)

        for record in self._read_jsonl(self.input_file):
            total_read += 1

            text = self._first_text(
                record,
                (
                    "contextualized_text",
                    "retrieval_text",
                    "text",
                    "chunk_text",
                ),
            )

            if not text:
                skipped_empty += 1
                self.logger.warning(
                    "Skipping record %d because it contains no usable text.",
                    total_read,
                )
                continue

            # Prefer the chunk ID assigned during chunking.
            original_id = record.get("chunk_id") or record.get("id")
            if original_id is None:
                document_id = record.get("document_id", "document")
                original_id = f"{document_id}:line:{total_read}"

            chunk_id = str(original_id)

            if chunk_id in seen_ids:
                raise ValueError(
                    f"Duplicate chunk_id '{chunk_id}' encountered. "
                    "Each chunk must have a unique, stable identifier."
                )
            seen_ids.add(chunk_id)

            records_batch.append(record)
            texts_batch.append(text)
            payloads_batch.append(
                self._prepare_payload(record, text, chunk_id)
            )
            ids_batch.append(self._point_id(chunk_id))

            if len(records_batch) >= self.batch_size:
                flush_batch()

        flush_batch()

        collection_info = self.client.get_collection(self.collection_name)

        summary = {
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "input_file": str(self.input_file.resolve()),
            "qdrant_path": str(self.qdrant_path.resolve()),
            "collection_name": self.collection_name,
            "embedding_model": self.model_name,
            "vector_size": self.vector_size,
            "max_sequence_length": self.model.max_seq_length,
            "input_records_read": total_read,
            "chunks_embedded": total_embedded,
            "points_upserted_this_run": total_upserted,
            "empty_chunks_skipped": skipped_empty,
            "collection_points_after_run": collection_info.points_count,
            "distance_metric": "cosine",
        }

        summary_path = self.log_dir / "embedding_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        self.logger.info("Embedding complete.")
        self.logger.info("Summary saved to %s", summary_path)
        self.logger.info(
            "Qdrant collection now contains %s points.",
            collection_info.points_count,
        )

        return summary

    def close(self) -> None:
        """Close the local Qdrant client."""
        self.client.close()


if __name__ == "__main__":
    # Adjust these paths if your project layout differs.
    cfg = get_config()

    INPUT_FILE = (
        cfg.root_dir
        / "Data"
        / "chunked_documents"
        / "all_chunks.jsonl"
    )
    load_dotenv()
    QDRANT_PATH = os.getenv("QDRANT_PATH","C:/Users/yadhu/vector_store")

    embedder = DocumentEmbedder(
        input_file=INPUT_FILE,
        qdrant_path=QDRANT_PATH,
        model_name=cfg.embedding.model,
        sparse_model_name=cfg.embedding.sparse_model_name,
        collection_name=os.getenv("QDRANT_COLLECTION","pfizer_documents"),
        log_dir=cfg.root_dir / "Data" / "embedded_documents",
        batch_size=cfg.embedding.batch_size,
        max_sequence_length=cfg.embedding.max_sequence_length,
        upsert_batch_size=cfg.embedding.upsert_batch_size,
        recreate_collection=cfg.embedding.recreate_collection,
        dense_vector_name=cfg.embedding.dense_vector_name,
        sparse_vector_name=cfg.embedding.sparse_vector_name,
    )

    try:
        result = embedder.run()
        print(json.dumps(result, indent=2))
    finally:
        embedder.close()
