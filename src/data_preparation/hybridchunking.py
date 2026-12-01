
"""
Production-oriented Docling JSON chunking pipeline.

Features:
    - Loads saved DoclingDocument JSON files recursively.
    - Uses Docling HybridChunker with a Hugging Face tokenizer.
    - Configures a 512-token chunk budget.
    - Saves per-document JSONL and a combined JSONL.
    - Preserves source paths, headings, captions, page numbers,
      and Docling source element references.
    - Logs progress and failures.
    - Writes a processing summary.

Install:
    pip install -U docling "docling-core[chunking]" transformers
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import (
    HuggingFaceTokenizer,
)
from docling_core.types.doc.document import DoclingDocument
from transformers import AutoTokenizer
from config.base_config import get_config


class DoclingJSONChunker:
    """Chunk serialized Docling documents for a RAG pipeline."""

    def __init__(
        self,
        input_dir: str | Path,
        output_dir: str | Path | None = None,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_tokens: int = 512,
        use_contextualized_text: bool = True,
        merge_peers: bool = True,
    ) -> None:
        """
        Args:
            input_dir: Directory containing Docling JSON files.
            output_dir: Output directory. Defaults to a sibling
                directory named 'chunked_documents'.
            embedding_model: Hugging Face model ID used to load
                the tokenizer. Use the tokenizer corresponding
                to your actual embedding model.
            max_tokens: Maximum token budget used by the chunker.
            use_contextualized_text: Use heading-enriched text
                as the retrieval and embedding input.
            merge_peers: Merge compatible small chunks.
        """
        self.input_dir = Path(input_dir)
        self.output_dir = (
            Path(output_dir)
            if output_dir is not None
            else self.input_dir.parent / "chunked_documents"
        )

        self.embedding_model = embedding_model
        self.max_tokens = max_tokens
        self.use_contextualized_text = use_contextualized_text
        self.merge_peers = merge_peers

        self.combined_output = self.output_dir / "all_chunks.jsonl"
        self.summary_output = self.output_dir / "processing_summary.json"
        self.log_path = self.output_dir / "chunking.log"

        # Create output directory before initializing file logging.
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger(
            f"{self.__class__.__name__}.{id(self)}"
        )
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False

        # Avoid duplicate handlers if the same instance is configured again.
        if not self.logger.handlers:
            formatter = logging.Formatter(
                "%(asctime)s | %(levelname)s | %(message)s"
            )

            file_handler = logging.FileHandler(
                self.log_path,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)

            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)

            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)

        # Load the tokenizer that matches the embedding model.
        self.logger.info(
            "Loading Hugging Face tokenizer: %s",
            self.embedding_model,
        )

        hf_tokenizer = AutoTokenizer.from_pretrained(
            self.embedding_model
        )

        # Docling uses this tokenizer to measure chunk sizes.
        docling_tokenizer = HuggingFaceTokenizer(
            tokenizer=hf_tokenizer,
            max_tokens=self.max_tokens,
        )

        self.chunker = HybridChunker(
            tokenizer=docling_tokenizer,
            merge_peers=self.merge_peers,
            repeat_table_header=True,
        )

        self.logger.info(
            "Initialized chunker with max_tokens=%d",
            self.max_tokens,
        )

    # --------------------------------------------------------
    # Utilities
    # --------------------------------------------------------

    @staticmethod
    def _hash(value: str) -> str:
        """Return a SHA-256 hexadecimal digest."""
        return hashlib.sha256(
            value.encode("utf-8")
        ).hexdigest()

    def _chunk_id(
        self,
        relative_path: str,
        chunk_index: int,
        text: str,
    ) -> str:
        """
        Generate a reproducible ID for the same source, chunk
        order, and chunk text.

        IDs can change if the source content or chunk boundaries
        change. Reindex changed documents when updating the corpus.
        """
        value = f"{relative_path}|{chunk_index}|{text}"
        return self._hash(value)

    def _discover_json_files(self) -> list[Path]:
        """Find input JSON files, excluding the output directory."""
        if not self.input_dir.is_dir():
            raise NotADirectoryError(
                f"Input directory not found: {self.input_dir}"
            )

        files = []

        for path in self.input_dir.rglob("*.json"):
            if not path.is_file():
                continue

            # Do not process generated JSON files if the output
            # directory happens to be inside the input directory.
            if path.is_relative_to(self.output_dir):
                continue
            if path.name.lower() == "metadata.json":
                continue
            files.append(path)

        return sorted(files)

    def _extract_provenance(
        self,
        chunk: Any,
    ) -> dict[str, Any]:
        """
        Extract source element references and page information
        from Docling chunk metadata.

        The exact provenance available depends on the source PDF
        and its conversion results.
        """
        metadata = getattr(chunk, "meta", None)
        doc_items = getattr(metadata, "doc_items", []) or []

        page_numbers = set()
        source_refs = []
        source_types = []

        for item in doc_items:
            ref = getattr(item, "self_ref", None)
            if ref:
                source_refs.append(str(ref))

            # Preserve the source item label when available.
            label = getattr(item, "label", None)
            if label is not None:
                source_types.append(str(label))

            for provenance in (
                getattr(item, "prov", []) or []
            ):
                page_no = getattr(
                    provenance,
                    "page_no",
                    None,
                )

                if page_no is not None:
                    page_numbers.add(int(page_no))

        return {
            "page_numbers": sorted(page_numbers),
            "source_item_refs": source_refs,
            "source_item_types": source_types,
        }

    # --------------------------------------------------------
    # Document processing
    # --------------------------------------------------------

    def load_document(
        self,
        json_path: str | Path,
    ) -> DoclingDocument:
        """Deserialize a saved DoclingDocument JSON file."""
        return DoclingDocument.load_from_json(
            Path(json_path)
        )

    def load_document_metadata(self, json_path):
        with Path(json_path).with_name("metadata.json").open("r",encoding="utf-8") as f:
            data = json.load(f)
        return data

    def chunk_document(
        self,
        json_path: str | Path,
    ) -> list[dict[str, Any]]:
        """Convert one saved DoclingDocument into chunk records."""
        json_path = Path(json_path)
        relative_path = json_path.relative_to(
            self.input_dir
        ).as_posix()

        self.logger.info("Loading document: %s", relative_path)

        document = self.load_document(json_path)
        document_metadata = self.load_document_metadata(json_path)
        records = []

        for index, chunk in enumerate(
            self.chunker.chunk(dl_doc=document)
        ):
            # Original chunk content.
            raw_text = chunk.text

            # Heading-enriched content intended for embedding.
            contextualized_text = self.chunker.contextualize(
                chunk
            )

            retrieval_text = (
                contextualized_text
                if self.use_contextualized_text
                else raw_text
            )

            metadata = chunk.meta

            # Extract provenance before serializing the record.
            provenance = self._extract_provenance(chunk)

            # Retain the hierarchy supplied by Docling.
            headings = list(
                getattr(metadata, "headings", None) or []
            )
            captions = list(
                getattr(metadata, "captions", None) or []
            )

            record = {
                "chunk_id": self._chunk_id(
                    relative_path,
                    index,
                    raw_text,
                ),
                "document_id": relative_path,
                "source_json": relative_path,
                "chunk_index": index,

                # Keep raw and contextualized text separately.
                "text": raw_text,
                "contextualized_text": contextualized_text,
                "retrieval_text": retrieval_text,

                # Useful for filtering and result citations.
                "headings": headings,
                "section_path": headings,
                "captions": captions,
                **provenance,

                "document_metadata": document_metadata,
                # Record the configuration for reproducibility.
                "chunking": {
                    "strategy": "Docling HybridChunker",
                    "max_tokens": self.max_tokens,
                    "tokenizer_model": self.embedding_model,
                },
            }

            records.append(record)

        self.logger.info(
            "Generated %d chunks for %s",
            len(records),
            relative_path,
        )

        return records

    # --------------------------------------------------------
    # Persistence
    # --------------------------------------------------------

    @staticmethod
    def _write_jsonl(
        records: list[dict[str, Any]],
        output_path: Path,
    ) -> None:
        """Write each record as one UTF-8 JSONL line."""

        with output_path.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    def _document_output_path(
        self,
        json_path: Path,
    ) -> Path:
        """Create a collision-resistant output filename."""
        relative_path = json_path.relative_to(
            self.input_dir
        ).as_posix()

        suffix = self._hash(relative_path)[:10]

        return self.output_dir / (
            f"{json_path.stem}_{suffix}.jsonl"
        )

    # --------------------------------------------------------
    # Batch pipeline
    # --------------------------------------------------------

    def process_all(self) -> dict[str, Any]:
        """
        Process all input JSON files.

        Writes:
            - One JSONL file per source JSON.
            - One combined JSONL file.
            - A processing summary.
        """
        json_files = self._discover_json_files()

        successful_files = 0
        failed_files = 0
        total_chunks = 0
        failures = []

        self.logger.info(
            "Discovered %d JSON files.",
            len(json_files),
        )

        # Write combined output incrementally to limit memory use.
        with self.combined_output.open(
            "w",
            encoding="utf-8",
        ) as combined_file:

            for file_index, json_path in enumerate(
                json_files,
                start=1,
            ):
                self.logger.info(
                    "[%d/%d] Processing %s",
                    file_index,
                    len(json_files),
                    json_path.name,
                )

                try:
                    records = self.chunk_document(json_path)

                    # Save this source document's chunks.
                    individual_output = (
                        self._document_output_path(json_path)
                    )

                    self._write_jsonl(
                        records,
                        individual_output,
                    )

                    # Also append each chunk to the combined file.
                    for record in records:
                        combined_file.write(
                            json.dumps(
                                record,
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                    successful_files += 1
                    total_chunks += len(records)

                except Exception as exc:
                    failed_files += 1

                    error_record = {
                        "source_json": str(json_path),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                    failures.append(error_record)

                    # Keep processing the remaining documents.
                    self.logger.exception(
                        "Failed to process %s",
                        json_path,
                    )

        summary = {
            "input_directory": str(self.input_dir),
            "output_directory": str(self.output_dir),
            "embedding_model": self.embedding_model,
            "max_tokens": self.max_tokens,
            "total_json_files": len(json_files),
            "successful_files": successful_files,
            "failed_files": failed_files,
            "total_chunks": total_chunks,
            "combined_output": str(self.combined_output),
            "failures": failures,
        }

        with self.summary_output.open(
            "w",
            encoding="utf-8",
        ) as summary_file:
            json.dump(
                summary,
                summary_file,
                indent=2,
                ensure_ascii=False,
            )

        self.logger.info(
            "Finished. Successful=%d, failed=%d, chunks=%d",
            successful_files,
            failed_files,
            total_chunks,
        )

        self.logger.info(
            "Combined output: %s",
            self.combined_output,
        )

        self.logger.info(
            "Summary: %s",
            self.summary_output,
        )

        return summary




# ------------------------------------------------------------
# Executable entry point
# ------------------------------------------------------------

if __name__ == "__main__":
    cfg = get_config()
    INPUT_DIRECTORY = cfg.root_dir / "Data/parsed_documents"


    # IMPORTANT:
    # Replace this model ID with the embedding model you actually
    # intend to use. The tokenizer should match that model.
    EMBEDDING_MODEL = cfg.embedding.model_name

    pipeline = DoclingJSONChunker(
        input_dir=INPUT_DIRECTORY,
        output_dir=cfg.root_dir / "Data/chunked_documents",
        embedding_model=EMBEDDING_MODEL,
        max_tokens=cfg.ingestion.max_tokens,
        use_contextualized_text=cfg.ingestion.use_contextualized_text,
        merge_peers=cfg.ingestion.merge_peers,
    )

    result = pipeline.process_all()

    print("\nProcessing summary:")
    print(json.dumps(result, indent=2, ensure_ascii=False))
