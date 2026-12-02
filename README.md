# Agentic RAG on Pfizer Documents

A retrieval pipeline for question answering over Pfizer PDF documents. It converts PDFs to structured text with OCR and table extraction, chunks them with heading-aware hybrid chunking, indexes them in Qdrant with both dense and sparse (BM25) vectors, and retrieves with LLM-driven query transformation, hybrid search, reciprocal rank fusion (RRF) and cross-encoder reranking. Experiments are tracked with MLflow.

## Features

- **Robust PDF parsing** with [Docling](https://github.com/docling-project/docling), including full-page OCR (RapidOCR) for scanned documents and table structure recognition.
- **Structure-aware chunking** using Docling's `HybridChunker` with a 512-token budget. Chunks keep their headings, captions, page numbers and source element references, so answers can be cited.
- **Hybrid indexing** in Qdrant: dense embeddings (`BAAI/bge-small-en-v1.5`) plus sparse BM25 vectors (`Qdrant/bm25`) with server-side IDF.
- **Query transformation** via an LLM (Groq), with three strategies:
  - `rewrite`: turn the query into a standalone query, using chat history if provided.
  - `multi_query`: generate several diverse queries to improve recall.
  - `hyde`: generate a hypothetical answer passage for dense search.
- **Two-stage retrieval**:
  1. Hybrid dense + sparse search with Qdrant-native RRF fusion (with optional metadata filtering).
  2. Cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) of the fused candidates.
- **Graceful degradation**: if query transformation fails, the original query is used. If reranking fails, the RRF order is used. Both events are flagged in the result.
- **Evaluation and tracking**: `run_retrieve.py` runs a ground-truth question set through the pipeline and logs parameters, latencies, fallback rates and per-query results to MLflow.

## Architecture

```mermaid
flowchart LR
    A[Pfizer PDFs] --> B[pdf_converter.py<br/>Docling + OCR]
    B --> C[hybridchunking.py<br/>HybridChunker, 512 tokens]
    C --> D[embedding.py<br/>dense + BM25 vectors]
    D --> E[(Qdrant<br/>pfizer_documents)]

    Q[User query] --> T[query_transformation.py<br/>rewrite / multi_query / HyDE]
    T --> H[hybrid_retriever.py<br/>dense + sparse prefetch, RRF]
    E --> H
    H --> R[cross_encoder_reranker.py<br/>top-k]
    R --> O[Ranked chunks with metadata]
```

## Repository Structure

| File | Purpose |
|---|---|
| `pdf_converter.py` | Converts PDFs to Markdown and Docling JSON (OCR and table structure enabled). Writes `document.md`, `document.json` and `metadata.json` per PDF. |
| `hybridchunking.py` | Chunks Docling JSON into `all_chunks.jsonl` (plus per-document JSONL files and a processing summary). |
| `embedding.py` | Embeds chunks (dense + sparse) and upserts them into a Qdrant collection. |
| `query_transformation.py` | Async, provider-agnostic `QueryTransformer` with retries, timeouts and fallback. |
| `hybrid_retriever.py` | `QdrantHybridRetriever`: multi-branch dense/sparse prefetch fused with RRF. |
| `cross_encoder_reranker.py` | `CrossEncoderReranker`: reranks candidates, falling back to RRF order on failure. |
| `retrieve.py` | `RetrievalPipeline` orchestrating retrieval and reranking, plus the Groq-backed `transform_query` helper. |
| `run_retrieve.py` | Benchmark and evaluation script that logs results to MLflow. |
| `mlflow.db` | Local MLflow tracking store (SQLite). |

The scripts also import `config.base_config.get_config()`, which supplies the settings listed under [Configuration](#configuration).

## Pipeline Details

### 1. PDF conversion (`pdf_converter.py`)
- Computes a SHA-256 hash of each PDF and uses its first 12 characters in the output folder name (`<pdf_stem>_<hash>`).
- Runs Docling with OCR (`RapidOcrOptions`, full-page mode) and table structure detection.
- Fails loudly on partial conversions or empty Markdown rather than saving bad output.
- Saves metadata: page, table and picture counts, parser and OCR settings.

### 2. Chunking (`hybridchunking.py`)
- Loads saved `DoclingDocument` JSON files recursively.
- Uses a Hugging Face tokenizer so chunk sizes are measured in tokens, with `merge_peers` and repeated table headers.
- Each chunk record contains `chunk_id` (SHA-256 of path, index and text), `text`, `contextualized_text` (heading-enriched), `retrieval_text`, `headings`, `captions`, `page_numbers`, `source_item_refs`, `document_metadata` and the chunking configuration.

### 3. Embedding and indexing (`embedding.py`)
- Embeds `contextualized_text` (falling back to `retrieval_text`, `text` or `chunk_text`) with a normalized dense model and a BM25 sparse model.
- Creates a Qdrant collection with named `dense` (cosine) and `sparse` (IDF modifier) vectors, or validates an existing one.
- Uses deterministic UUIDs derived from `chunk_id`, so re-running the pipeline updates points instead of duplicating them.
- Writes `embedding_summary.json` and `embedding.log`.

### 4. Retrieval (`query_transformation.py`, `hybrid_retriever.py`, `cross_encoder_reranker.py`, `retrieve.py`)
- **Dense branch** runs on the transformed queries. For HyDE, the hypothetical passage is used here.
- **Sparse branch** runs on the transformed queries, except for HyDE, where it uses the original query.
- All branches are prefetched in Qdrant and fused with RRF (`k=60`).
- The top candidates are rescored by the cross-encoder against the **original** query, and the top-k chunks are returned with scores, payload metadata and per-stage latencies.

## Getting Started

### Prerequisites
- Python 3.10+
- A running [Qdrant](https://qdrant.tech/) instance on `localhost:6333`
- A [Groq](https://console.groq.com/) API key (for query transformation)
- (Optional) An MLflow tracking server on `127.0.0.1:5000`

### Installation

```bash
git clone https://github.com/yadyad/Agentic_rag_on_pfizer_documents.git
cd Agentic_rag_on_pfizer_documents
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install docling "docling-core[chunking]" transformers sentence-transformers \
            qdrant-client fastembed groq mlflow python-dotenv
```

Start Qdrant and (optionally) MLflow:

```bash
docker run -p 6333:6333 qdrant/qdrant
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

### Environment variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
QDRANT_COLLECTION=pfizer_documents
QDRANT_PATH=/path/to/vector_store
```

### Configuration

Settings are read through `get_config()` (`config/base_config.py`). The keys used by the code are:

| Key | Used for |
|---|---|
| `root_dir` | Project root for the `Data/` folders |
| `embedding.model` / `embedding.model_name` | Dense embedding model |
| `embedding.sparse_model_name` | Sparse (BM25) model |
| `embedding.dense_vector_name`, `embedding.sparse_vector_name` | Named vectors in Qdrant |
| `embedding.batch_size`, `embedding.upsert_batch_size`, `embedding.max_sequence_length`, `embedding.recreate_collection` | Embedding and indexing behaviour |
| `ingestion.max_tokens`, `ingestion.use_contextualized_text`, `ingestion.merge_peers` | Chunking behaviour |
| `retrieval.hybrid_retriever.prefetch_limit`, `retrieval.hybrid_retriever.rrf_limit` | Candidates per branch and after fusion |
| `retrieval.cross_encoder_reranker.top_k` | Final number of chunks returned |
| `retrieval.query_transformation.strategy` | `rewrite`, `multi_query` or `hyde` |

## Usage

Run the stages in order from the project root:

```bash
# 1. Convert PDFs (all PDFs in Data/Pfizer_sample_20, or a single file)
python pdf_converter.py
python pdf_converter.py --single-pdf --pdf path/to/file.pdf --output parsed_documents

# 2. Chunk the parsed documents  ->  Data/chunked_documents/all_chunks.jsonl
python hybridchunking.py

# 3. Embed and index into Qdrant
python embedding.py

# 4. Evaluate retrieval and log to MLflow
python run_retrieve.py
```

### Using the retrieval pipeline in code

```python
import asyncio
from retrieve import RetrievalPipeline, transform_query

# retriever and reranker are built as in run_retrieve.py
pipeline = RetrievalPipeline(retriever=retriever, reranker=reranker)

transformation = asyncio.run(transform_query("What are the storage conditions for the vaccine?", "multi_query"))
result = pipeline.run(transformation=transformation)

for chunk in result.chunks:
    print(chunk.score, chunk.payload.get("headings"), chunk.payload.get("page_numbers"))
    print(chunk.text[:300], "\n")
```

`RetrievalResult` includes the ranked chunks, whether the reranker fell back (`used_rerank_fallback`), stage 1, stage 2 and total latency in milliseconds, and metadata about the retrieval branches.

## Evaluation

`run_retrieve.py` loads `test/RAG_test/ground_truth.json`, runs each question through query transformation, hybrid retrieval and reranking, and logs to the MLflow experiment `pfizer_rag_retrieval`:

- **Parameters**: query strategy, number of queries, embedding model, `prefetch_limit`, `rrf_limit`, `rrf_k`, `rerank_top_k`
- **Metrics**: average stage 1, stage 2 and total latency; query-transformation fallback rate; rerank fallback rate
- **Artifact**: `per_query_results.json` with transformed queries, retrieved chunk IDs and top score for each question

View results at <http://127.0.0.1:5000>.

## Tech Stack

Docling · RapidOCR · Hugging Face Transformers · Sentence-Transformers · FastEmbed · Qdrant · Groq (`openai/gpt-oss-120b`) · MLflow

## Roadmap

- [ ] Answer-generation step on top of the retrieved context, with citations
- [ ] Agent loop that decides when to retrieve, re-query or answer
- [ ] Retrieval quality metrics (recall@k, MRR) against the ground-truth set
- [ ] Metadata and role-based filtering (the retriever already supports `query_filter`)

## License

Add a license of your choice, e.g. MIT.
