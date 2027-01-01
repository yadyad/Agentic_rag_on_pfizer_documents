# The Different steps and assumptions taken during the project
## PDF Parsing ##
1) Pfizer document dataset was downloaded from kaggle
    1) All the documents released so far by Pfizer about the Covid-19 vaccine:

    2) the folders Rel_ddmmyyyy correspond to batches prepared by Public Health and Medical Professionals for Transparency https://phmpt.org/
each contains multiple .xpt files (SAS format) along with corresponding .pdf
    3) Court_Documents gathers the available docs on court proceedings
2) out of 1gb of data available 20 pdf documents are randomly selected
    1) This is to test and figure out data pipeline before going through the whole data pipeline
3) Docling is used to convert the pdf to markdown format, preserving the reading formats and table structure.
4) for documents which are scanned rapidOCR is used with docling to understand these.
5) After going through the converted document
    * I found that some of the information where encripted like patient name etc
    * but these were able to see direclty in pdf document
    * so tried a different apprach with force ocr on but that did not work out
    * hence keeping initial document as is
## Chunking ##
### Pipeline ###
1) Parsed documents are extracted
   * The saved json docling files are extracted and reconstructed into a docling document
2) Load the huggingface tokenizer
   * The embedding model used is all-MiniLM-L6-v2
     * this is a small model for testing, need to check other models also afterwards
     * the chunking size is 512
3) Use docling hybrid chunker to split documents
    * Docling's HybridChunker first respects the document's structural elements, such as paragraphs, headings, lists and tables. It then splits chunks that exceed the token budget and, when possible, merges undersized neighboring chunks with compatible headings and captions
    * Using chunked contextualize, produces a text representation enriched with relevant document context, typically the heading path and chunk content.
4) The output from the chunker contains
   1) Raw chunk
   2) Contextualised Chunk
   3) The output looks like
   ```
    record = {
    "chunk_id": ..., 
    "document_id": relative_path,
    "source_json": relative_path,
    "chunk_index": index,
    "text": raw_text,
    "contextualized_text": contextualized_text,
    "retrieval_text": retrieval_text,
    "headings": headings,
    "section_path": headings,
    "captions": captions,
    **provenance,
    "document_metadata": document metadata gathered from metadata file of the document
    }
    ```
5) Once the chunker produces each chunk, the code collects its source information.- This is important for RAG because a retrieved passage can be traced back to its source document and, where available, its page and document element. The helper extracts:
   - source_item_refs, which identify source elements in the Docling document.
   - source_item_types, which preserve element labels where available.
   - page_numbers, which record the source pages associated with the chunk.
   
5) Save Jsonl ouptut

<mark>There is one important issue to check before adding overlap: this embedding model's standard Sentence Transformers configuration uses a maximum sequence length of 256 tokens. A chunk budget of 518 may therefore allow text that the embedding model later truncates, depending on how you generate embeddings and configure the model. The tokenizer's ability to count 518 tokens does not mean the embedding model will process all 518.</mark>

## Embedding ##

### Experimental setup ###
The experimental setup for embedding
1) #### Embedding Pipeline ####
   1) This create a dense vectors from chunks
   2) decided to use qdrant as vector store because 
      1) as it is a dedicated vector store
      2) we dont have any other relational database to compare hence removed pgvector
      3) Elastic search is also a possible alternative for this
   3) The jsonl file is read and converted to a python dictionary
   4) then the metadata is added
   5) the chunks are encoded as vectors
   6) these vectors are stored in qdrant vector store

## Retieval ##

1) ### Query Transformation ###
   1) Can select from three types of query transformation
      * Query rewriting
      * Multi-query
      * Hypothetical Document Embedding(HyDE)
   2) The problems handled during query ingestion involves
      * LLM hanging or network stalls - retries after timeout, then fallback
      * API limits - exponential backoff with fallback
      * prompt ingestion - separates into system, uses queries and conversation history

2) ### Hybrid Retriever ###
   1) Combines two parallel searches inside Qdrant to maximize **recall** (fetching the top 30–100 candidate chunks):
      - **Dense Vector Search:** Uses `SentenceTransformer` (`normalize_embeddings=True`) to capture semantic meaning and conceptual matches.
      - **Sparse Keyword Search (BM25):** Uses `FastEmbed` (`Qdrant/bm25`) for exact lexical matching—catching drug codes, protocol IDs, acronyms, and domain jargon that dense vectors miss.
      - **Metadata / RBAC Filtering:** Applies Qdrant `models.Filter` during graph traversal (pre-filtering) so unauthorized or out-of-scope chunks are skipped before ranking.
   2) **Query Routing (HyDE Handling):**
      - For `rewrite` and `multi_query`, `transformed_queries` are sent to both dense and sparse encoders.
      - For `hyde`, `transformed_queries` (the hypothetical passage) is sent only to the **dense** encoder, while `original_query` is sent to the **sparse (BM25)** encoder so hallucinated LLM terms do not pollute exact keyword matching.
   3) **Result Fusion (Reciprocal Rank Fusion - RRF):**
      - Because dense cosine similarity and sparse BM25 scores operate on incompatible scales, all dense and sparse branches are submitted as `models.Prefetch` sub-queries in a single `client.query_points()` call.
      - Qdrant executes RRF server-side (`models.RrfQuery`, default `k=60`), merging lists by rank position and returning only the top `rrf_limit` (e.g., 40) payloads over the network.
   4) The problems handled during hybrid retrieval involve:
      - **Provider lock-in:** Decoupled behind `DenseEmbedder` and `SparseEmbedder` Python `Protocol` interfaces so embedding models can be swapped without touching retriever logic.
      - **Empty sparse vectors:** Queries containing only stopwords produce empty sparse `indices`; those branches are skipped rather than sending invalid vectors to Qdrant.
      - **Missing or blank payload text:** Points missing the `"text"` payload key are filtered out and logged in `metadata["dropped_empty_payloads"]` before reaching the reranker.
      - **Accidental RBAC filter bypass:** `require_filter=True` raises a `ValueError` if a caller forgets to pass a `query_filter`.
      - **Config mismatches:** Fails fast at startup if `prefetch_limit < rrf_limit` or `rrf_k <= 0`.

<mark>Important prerequisite for Hybrid Search: the Qdrant collection must be created with named vectors (`"dense"` + `"sparse"` with `Modifier.IDF` for server-side BM25 IDF). Also ensure `FastEmbedSparse` uses `embed()` during ingestion and `query_embed()` during retrieval.</mark>

3) ### Cross-Encoder Reranker ###
   1) Takes the top 30–50 fused candidates from Stage 1 and prioritizes **precision**, narrowing them down to the final **top 5–10 chunks** for the LLM prompt.
   2) Uses a Cross-Encoder model (e.g., `Xenova/ms-marco-MiniLM-L-6-v2` via `FastEmbed` `TextCrossEncoder`, wrapped in a `RerankerModel` `Protocol`).
   3) Always scores `(original_query, chunk.text)` pairs—never scoring against a HyDE passage or a single rewrite—so relevance is judged against the user's true intent.
   4) Supports optional `min_score` thresholding to drop low-confidence chunks.
   5) The problems handled during reranking involve:
      - **Reranker failure / timeout / OOM:** Catches exceptions, logs the error, sets `used_rerank_fallback=True`, and safely returns the top-K Stage 1 RRF results instead of crashing the request.
      - **Zero candidates from Stage 1:** Short-circuits cleanly and returns an empty list without calling the reranker model.
      - **Score count mismatch:** Raises an explicit error (triggering the fallback) if the model returns a different number of scores than input candidates.

4) ### Retrieval Pipeline Orchestrator ###
   1) Connects `QdrantHybridRetriever` (Stage 1 & RRF) and `CrossEncoderReranker` (Stage 2) into a single reusable `RetrievalPipeline.run()` entry point consuming `TransformationResult`.
   2) Returns an immutable `RetrievalResult` dataclass containing:
   ```python
   RetrievalResult(
       original_query=...,
       chunks=[...],              # Final top-K RetrievedChunk objects
       used_rerank_fallback=...,  # True if reranker failed and fell back to RRF
       rerank_error=...,          # Error type and message if fallback triggered
       stage1_latency_ms=...,     # Hybrid search + RRF latency
       stage2_latency_ms=...,     # Cross-encoder reranking latency
       total_latency_ms=...,      # End-to-end retrieval latency
       metadata={...},            # Strategy, branch counts, dropped payloads, final count
   )
   
## Experiment ##
Use MLFlow for experiments  
The mlflow server can be started using the following url  
mlflow server --backend-store-uri sqlite:///C:/Users/yadhu/PycharmProjects/Agentic_rag_on_pfizer_documents/mlflow.db --host 127.0.0.1 --port 5000  


## FastAPI Endpoint ##
For creating the backend application available to the frontend, Rest APIs are created and exposed using FastAPI  
The Fast API app is in src/router/query_results
