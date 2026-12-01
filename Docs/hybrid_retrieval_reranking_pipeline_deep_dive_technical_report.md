# Production Hybrid Retrieval & Reranking Pipeline
**Step-by-Step Analysis of `hybrid_retriever.py`, `reranker.py`, and `pipeline.py` for Qdrant**

---

## 1. System Architecture & Dependency Design

This retrieval architecture is partitioned into three modules with a strict, acyclic dependency chain: `hybrid_retriever.py` defines the core data contracts and Stage 1/2 retrieval logic; `reranker.py` imports only `RetrievedChunk` from `hybrid_retriever.py` to perform Stage 3 precision scoring; and `pipeline.py` orchestrates both stages into a single callable entry point.

Two design patterns make the codebase reusable across any embedding model, reranker vendor, or application stack. First, all inter-stage payloads are immutable dataclasses (`@dataclass(frozen=True)`), preventing downstream stages from mutating upstream results. Second, external ML models are injected via Python `Protocol` interfaces rather than concrete classes, decoupling the retrieval logic from specific SDKs such as FastEmbed, OpenAI, SentenceTransformers, or Cohere.

| Module | Pipeline Stage | Primary Responsibility | Imports From |
| :--- | :--- | :--- | :--- |
| `hybrid_retriever.py` | Stage 1 & Stage 2 | Query routing, dense/sparse embedding, RBAC filtering, Qdrant-native RRF fusion, payload sanitization | `qdrant_client` (external only) |
| `reranker.py` | Stage 3 | Cross-encoder pair scoring, score thresholding, top-K slicing, fault-tolerant fallback | `hybrid_retriever.py` |
| `pipeline.py` | Orchestration | End-to-end execution, per-stage latency measurement, unified telemetry aggregation | `hybrid_retriever.py`, `reranker.py` |

---

## 2. Deep Dive: `hybrid_retriever.py`

`hybrid_retriever.py` bridges the output of `QueryTransformer.transform()` to Qdrant's vector search engine. It is responsible for maximizing recall by executing parallel dense (semantic) and sparse (lexical BM25) searches under strict metadata filters, then merging the ranked lists using Reciprocal Rank Fusion (RRF).

### 2.1 Immutable Data Contracts & Protocols

The file opens by declaring three frozen dataclasses and two structural protocols:

* **`TransformationResult`:** Mirrors the exact output of `QueryTransformer.transform()`, carrying `original_query`, `strategy` (`"rewrite"`, `"multi_query"`, or `"hyde"`), `transformed_queries`, fallback status, and latency.
* **`SparseVectorData`:** A vendor-neutral representation of a sparse vector (parallel `indices: list[int]` and `values: list[float]`) so any BM25 or SPLADE encoder can plug into the retriever.
* **`RetrievedChunk`:** The unified document unit passed downstream, storing `point_id`, sanitized `text`, numeric `score`, full Qdrant `payload`, and a `stage` literal (`"hybrid_rrf"` or `"reranked"`) for auditability.
* **`DenseEmbedder` & `SparseEmbedder`:** Protocols requiring a single `embed_queries(texts)` method. Batching queries in one list call minimizes network round-trips and GPU kernel launch overhead during `multi_query` fan-out.

### 2.2 Fail-Fast Configuration (`HybridRetrieverConfig`)

`HybridRetrieverConfig` centralizes all operational parameters: collection name, named vector keys (`"dense"` and `"sparse"`), payload text key, `prefetch_limit` (default 100), `rrf_limit` (default 40), `rrf_k` (default 60), HNSW search accuracy (`hnsw_ef=128`), and `require_filter=True`.

Its `__post_init__` hook enforces two invariants at startup: `prefetch_limit >= rrf_limit` and `rrf_k > 0`. Validating these at initialization prevents silent recall degradation where Qdrant would otherwise return fewer fused candidates than the reranker expects.

### 2.3 Step-by-Step Execution of `QdrantHybridRetriever.retrieve()`

1. **Step 1 — RBAC & Tenant Filter Guard:** Before touching any embedder or database, the method checks `if self._config.require_filter and query_filter is None` and raises a `ValueError`. In multi-tenant or role-based environments, this prevents an omitted filter argument from silently executing an unrestricted collection-wide search.
2. **Step 2 — Strategy-Aware Query Routing (`_select_branch_queries`):** The method verifies that `transformed_queries` is non-empty, then splits queries by search branch. For `"rewrite"` and `"multi_query"`, both dense and sparse encoders receive `transformed_queries`. For `"hyde"`, the dense encoder receives the hypothetical answer passage, while the sparse (BM25) encoder receives `[transformation.original_query]`. This prevents hallucinated vocabulary in a HyDE passage from triggering false-positive keyword matches.
3. **Step 3 — Batch Embedding & Cardinality Verification:** Both embedders are invoked once each for their respective query lists. Immediately afterward, the retriever asserts that the number of returned vectors matches the number of input queries, raising a `RuntimeError` if a faulty adapter silently drops or duplicates items.
4. **Step 4 — Constructing Qdrant `Prefetch` Branches:** Every dense vector becomes a `models.Prefetch` targeting `dense_vector_name` with `hnsw_ef` and `query_filter` applied during graph traversal. Every sparse vector becomes a `models.Prefetch` targeting `sparse_vector_name`. Crucially, if a sparse vector has empty `indices` (for example, a query containing only stopwords), that branch is skipped rather than sending an invalid empty sparse vector to Qdrant. If zero prefetches survive, a `RuntimeError` is raised.
5. **Step 5 — Qdrant-Native Reciprocal Rank Fusion:** All prefetches are submitted in a single `client.query_points()` RPC using `models.RrfQuery(rrf=models.Rrf(k=self._config.rrf_k))`. Executing RRF server-side avoids transferring hundreds of unranked payloads over the network and merges incompatible score scales (cosine similarity vs. BM25) purely by rank position.
6. **Step 6 — Payload Sanitization & Telemetry:** The retriever iterates over `response.points`, extracting `payload.get(text_payload_key)`. Any point with a missing, non-string, or whitespace-only text field is dropped and counted in `dropped_empty_payloads` rather than crashing the downstream cross-encoder tokenizer. Valid points are wrapped in `RetrievedChunk(..., stage="hybrid_rrf")` and returned alongside a metadata dictionary tracking branch counts and raw candidate totals.

---

## 3. Deep Dive: `reranker.py`

`reranker.py` implements Stage 3 precision filtering. While Stage 1/2 optimizes for recall by casting a wide net of 30–50 chunks, a cross-encoder evaluates the raw user query and each candidate chunk jointly through full cross-attention, yielding substantially higher relevance accuracy for the final 5–10 chunks injected into the LLM prompt.

### 3.1 Protocol & Constructor Validation

`RerankerModel` defines a single method: `score(query: str, documents: Sequence[str]) -> list[float]`, where returned scores must align positionally with `documents`. In `CrossEncoderReranker.__init__`, `top_k` (default 8) is validated to be strictly positive, and an optional `min_score` threshold can be configured to discard low-relevance chunks even if fewer than `top_k` survive.

### 3.2 Step-by-Step Execution of `CrossEncoderReranker.rerank()`

1. **Step 1 — Empty-Candidate Short-Circuit:** If strict metadata filters in Stage 1 yielded zero candidates (`not candidates`), `rerank()` immediately returns `([], False, None)`. This prevents unnecessary network calls and avoids empty-batch exceptions thrown by many reranker SDKs.
2. **Step 2 — Cross-Encoder Scoring Against `original_query`:** Inside a `try` block, candidate texts are extracted into a flat list and scored against `original_query`—never against a HyDE passage or a single rewritten variant—ensuring final precision reflects the user's true intent.
3. **Step 3 — Score-Count Verification:** The method verifies `len(scores) == len(candidates)`. If an external reranker API truncates or drops results, a `RuntimeError` is raised so the fallback handler can take over cleanly instead of silently misaligning scores with chunks via `zip()`.
4. **Step 4 — Thresholding, Immutable Re-Wrapping & Sorting:** Surviving candidates (those meeting `min_score`, if set) are wrapped in new `RetrievedChunk` instances with their updated cross-encoder score and `stage="reranked"`. The list is sorted in descending score order and sliced to `[: self._top_k]`.
5. **Step 5 — Fault-Tolerant Fallback Path:** If any exception occurs during scoring (network timeout, API rate limit, GPU OOM, or score-count mismatch), the `except Exception` block logs the full stack trace via `logger.exception()`, formats `error_msg` as `"ExceptionType: message"`, and returns `(list(candidates[: self._top_k]), True, error_msg)`. The user still receives the top-K RRF-ordered chunks without an outage, while observability systems are alerted via the fallback flag.

> **Architectural Note on Score Semantics:** Because Stage 1/2 outputs RRF scores (typically `0.01–0.05`) and Stage 3 outputs cross-encoder logits or probabilities, `RetrievedChunk.stage` explicitly tags each chunk as `"hybrid_rrf"` or `"reranked"`. Downstream consumers should never apply cross-encoder score thresholds when `used_rerank_fallback` is `True`.

---

## 4. Deep Dive: `pipeline.py`

`pipeline.py` is the thin orchestration layer that binds `QdrantHybridRetriever` and `CrossEncoderReranker` into a single reusable interface for application code, APIs, or evaluation harnesses.

### 4.1 The `RetrievalResult` Output Contract

`RetrievalResult` is a frozen dataclass returning everything an LLM orchestration layer or monitoring stack needs: `original_query`, the final ordered `chunks`, reranker fallback indicators (`used_rerank_fallback`, `rerank_error`), granular latency breakdowns (`stage1_latency_ms`, `stage2_latency_ms`, `total_latency_ms`), and a unified `metadata` dictionary.

### 4.2 Step-by-Step Execution of `RetrievalPipeline.run()`

1. **Step 1 — Monotonic Timing Start:** Captures `t0 = time.perf_counter()` for high-resolution, clock-skew-immune latency measurement.
2. **Step 2 — Stage 1 & 2 Execution:** Calls `self._retriever.retrieve(transformation, query_filter)`, receiving the fused candidate list and `stage1_meta`. Records `t1 = time.perf_counter()`.
3. **Step 3 — Stage 3 Execution:** Passes `transformation.original_query` and the fused candidates into `self._reranker.rerank()`, receiving `final_chunks`, `used_fallback`, and `rerank_error`. Records `t2 = time.perf_counter()`.
4. **Step 4 — Telemetry Consolidation:** Computes millisecond durations rounded to two decimal places and merges upstream metadata (`strategy`, `query_transform_fallback`), Stage 1 telemetry (`dense_branch_count`, `sparse_branch_count`, `raw_candidates_returned`, `dropped_empty_payloads`), and `final_chunk_count` into a single immutable `RetrievalResult`.

---

## 5. Failure-Mode & Production Safeguard Matrix

The table below summarizes every explicit failure mode handled across the three modules and the exact runtime behavior enforced by the code.

| Failure Mode | File & Method | Runtime Safeguard |
| :--- | :--- | :--- |
| Missing RBAC / tenant filter | `hybrid_retriever.py` (`retrieve()`) | Raises `ValueError` immediately when `require_filter=True` and `query_filter is None`. |
| HyDE vocabulary polluting BM25 | `hybrid_retriever.py` (`_select_branch_queries()`) | Routes `transformed_queries` to dense and `[original_query]` to sparse when `strategy == "hyde"`. |
| Stopword-only sparse vector | `hybrid_retriever.py` (`retrieve()`) | Skips prefetches with empty `indices`; raises `RuntimeError` only if all branches are empty. |
| Missing or blank payload text | `hybrid_retriever.py` (`retrieve()`) | Drops invalid points before reranking and increments `metadata["dropped_empty_payloads"]`. |
| Misconfigured RRF limits | `hybrid_retriever.py` (`HybridRetrieverConfig.__post_init__()`) | Fails fast at startup if `prefetch_limit < rrf_limit` or `rrf_k <= 0`. |
| Zero candidates from strict filter | `reranker.py` (`rerank()`) | Short-circuits before invoking the reranker model and returns an empty `RetrievalResult`. |
| Reranker timeout, OOM, or mismatch | `reranker.py` (`rerank()`) | Logs exception, sets `used_rerank_fallback=True`, and returns top-K RRF candidates safely. |