# Retrieval upgrade (Advanced RAG and Retrieval Engineering)

This upgrade changes **retrieval and document processing only**. API contracts, auth, the agent, the LangGraph workflows, the frontend flows and the database layout are unchanged; every existing test still passes.

## 1. Audit: what the pipeline really was

* Retrieval was Atlas `$vectorSearch` filtered by `project_id`. The only "hybrid" option re-scored the *dense candidates* with BM25 — a candidate-only rescoring, not hybrid retrieval, since it could never surface a chunk the vector search missed. **It has been removed** and replaced by a real hybrid.
* Chunking was fixed 800/150 characters with no structure, titles or section metadata; identical chunks and identical uploads were stored again.
* Embeddings recorded no model/dimension, a changed model silently broke the index, and there was no migration path.

## 2. Architecture

```mermaid
flowchart TD
  Q[User question] --> QT[Query transformation<br/>normalise · acronyms · decomposition<br/>optional, deterministic]
  QT --> D[Dense retriever<br/>embed query → Atlas $vectorSearch<br/>filter project_id]
  QT --> B[BM25 retriever<br/>in-process inverted index<br/>per project, no embeddings]
  D --> F[Fusion<br/>weighted RRF or linear<br/>ranks + metadata preserved]
  B --> F
  F --> X[Near-duplicate removal]
  X --> R[Cross-encoder rerank<br/>optional, timeout + fallback]
  R --> T[Top-K RetrievedChunk<br/>with section/page/title + provenance]
  T --> C[Context builder → LLM → citations]
  T --> UI[Source panels]
```

Mode `dense | bm25 | hybrid` is `RETRIEVAL_MODE`. Dense and BM25 are separately callable (`services/retrieval/engine.py: dense_candidates, bm25_candidates`) and separately measurable. `retrieve_chunks` is still the single entry point used by the LangChain retriever, the LangGraph nodes and the agent's document-search tool, so **every** consumer (uploads → sessions → agent → combined doc+web research → source panels) gets the new retrieval without changes. Citations are still built from chunk metadata, never from model output.

| Component | File |
|---|---|
| Candidate type, trace/timings | `services/retrieval/types.py` |
| BM25 index, cache, retriever | `services/retrieval/bm25.py` |
| RRF / linear fusion | `services/retrieval/fusion.py` |
| Cross-encoder reranker | `services/retrieval/reranker.py` |
| Query transformation | `services/retrieval/query.py` |
| Orchestration, fallbacks | `services/retrieval/engine.py` |
| Structure-aware chunking | `services/rag/structure.py`, `chunker.py` |
| Re-embedding | `services/rag/reembed.py`, `scripts/reembed.py` |

### BM25
Okapi BM25 with configurable `k1`/`b`, built from the chunk text in MongoDB (embeddings are never loaded), always restricted to one project (isolation is re-checked when building). The index lives in a per-project LRU cache keyed by `(chunk count, newest chunk id)`, so it is rebuilt only when the project's chunks change; uploads and deletes also invalidate it explicitly. No external search service. It is in-process: it is per worker, and projects above `BM25_MAX_CHUNKS` fall back to dense.

### Fusion
Dense and BM25 each retrieve `top_k × RETRIEVAL_CANDIDATE_FACTOR` candidates independently. Weighted RRF (`score = Σ w / (k + rank)`, k = 60) is the default; min-max linear fusion is available. A chunk found by both keeps both ranks and scores. The displayed `score` is the dense similarity when available, else BM25 normalised to the best hit; `retrieval` carries `found_by`, ranks, fused and rerank scores for the UI/debugging.

### Fallbacks (all tested)
hybrid + BM25 unavailable → dense · hybrid + embedding/vector failure → BM25 · bm25 + unavailable → dense · dense mode keeps its old contract (vector failure → "search temporarily unavailable") · reranker missing, slow or failing → fused order kept, with a 60 s cool-down so a broken model never adds latency to each question.

### Reranker
`CrossEncoderReranker`: lazy, thread-safe, one model per process, batched, timeout, CPU. Off by default.

### Query transformation
Deterministic (no LLM call): UPPER-CASE acronym expansion from a glossary (+ `QUERY_GLOSSARY`), and decomposition of compound/comparison questions into at most `QUERY_MAX_SUBQUERIES` sub-queries. Sub-queries are fused with the **original question at double weight**, so a generated query can never displace it. Reranking always scores against the original question.

### Document processing
Heading-aware chunking (`CHUNKING_STRATEGY=structure`): Markdown/setext/numbered/ALL-CAPS headings, DOCX heading styles and PDF font-size analysis become section boundaries; chunks store `section`, `title`, `page`. The embedding input is `title > section\ntext` while stored text stays clean (so citations quote the document exactly). SHA-256 duplicate-upload detection per project (409, or `DUPLICATE_DOCUMENT_POLICY=allow`), identical chunks inside a document are dropped, Markdown is accepted, and optional OCR (`OCR_ENABLED`, PyMuPDF + Tesseract) handles scanned PDFs. The OCR path was exercised against a real Tesseract.

### Embeddings
Chunks store `embedding_model`, `embedding_dim`, `chunking`. Query/document consistency (query prefix on queries only), normalisation and batching were verified by tests. A vector index whose `numDimensions` differs from `EMBEDDING_DIMENSION` is reported by `/health/ready` as `dimension_mismatch` instead of failing silently. To change the model: set `EMBEDDING_MODEL`/`EMBEDDING_DIMENSION`, recreate the Atlas index, then `python -m scripts.reembed --all [--dry-run]` (or `--project ID`) re-embeds stored text in place without re-uploading. **The model was not replaced**: bge-small stays, because the comparison with bge-base could not be run here (see §5).

## 3. Evaluation method
36 hand-written questions over 12 documents (`evaluation/data/retrieval_cases.json`, `retrieval_corpus/`), in 7 categories: exact_keyword (6), semantic (6), technical_terminology (6), multi_section (5), similar_documents (5), ambiguous (4), insufficient_evidence (4). A chunk is relevant when it comes from a listed document and contains an evidence phrase, so labels are independent of the chunking strategy and every configuration and strategy sees identical questions. Ambiguous/insufficient-evidence questions with no relevant document are reported separately (abstention signal), not scored as ranking failures. Run: `python -m app.services.evaluation.cli --mode offline --only retrieval` (or `--mode live`). The same run is shown on the `/evaluation` page.

Metrics implemented (`retrieval_metrics.py`, unit-tested): Precision@K, Recall@K, MAP, MRR, nDCG@K, Hit@K, evidence recall, context precision, context relevance, diversity, duplicate retrieval rate, retrieval/rerank/total latency. Answer-level metrics (faithfulness, answer relevance, answer correctness, citation accuracy/completeness, abstention) remain in the existing RAG evaluation, which runs through whatever `RETRIEVAL_MODE` is configured; they are deterministic token-overlap heuristics, not LLM-judged.

## 4. Results (OFFLINE run, K = 5)
> **Read this first.** Offline, "dense" is a hashing bag-of-words embedder and the reranker is a lexical stand-in. These numbers prove the harness and the wiring (for example, an oracle scorer in `tests/test_retrieval_evaluation.py` drives MRR to 1.0), but say **nothing about bge or a real cross-encoder**. 31 answerable questions: differences of a few points are noise.

**chunking = `fixed`** (25 chunks)

| Configuration | P@5 | R@5 | MAP | MRR | nDCG@5 | Hit@5 | Retrieval ms | Rerank ms | Total ms |
|---|---|---|---|---|---|---|---|---|---|
| Dense only | 0.232 | 0.852 | 0.718 | 0.770 | 0.768 | 0.935 | 4.4 | 0.0 | 4.5 |
| BM25 only | 0.404 | 0.944 | 0.864 | 0.922 | 0.900 | 1.000 | 0.7 | 0.0 | 0.7 |
| Dense + BM25 (linear fusion) | 0.258 | 0.933 | 0.846 | 0.890 | 0.883 | 1.000 | 4.9 | 0.0 | 4.9 |
| Hybrid + RRF | 0.258 | 0.911 | 0.807 | 0.851 | 0.847 | 0.968 | 4.9 | 0.0 | 5.0 |
| Hybrid + RRF + reranker | 0.265 | 0.927 | 0.792 | 0.834 | 0.837 | 0.968 | 5.3 | 1.0 | 6.4 |
| Query transformation + hybrid | 0.252 | 0.895 | 0.784 | 0.836 | 0.829 | 0.968 | 5.5 | 0.0 | 5.5 |
| Query transformation + hybrid + reranker | 0.265 | 0.927 | 0.792 | 0.834 | 0.837 | 0.968 | 6.0 | 1.2 | 7.2 |

**chunking = `structure`** (40 chunks)

| Configuration | P@5 | R@5 | MAP | MRR | nDCG@5 | Hit@5 | Retrieval ms | Rerank ms | Total ms |
|---|---|---|---|---|---|---|---|---|---|
| Dense only | 0.194 | 0.812 | 0.611 | 0.644 | 0.672 | 0.903 | 6.1 | 0.0 | 6.1 |
| BM25 only | 0.333 | 0.935 | 0.800 | 0.831 | 0.843 | 0.968 | 0.6 | 0.0 | 0.6 |
| Dense + BM25 (linear fusion) | 0.232 | 0.952 | 0.791 | 0.825 | 0.842 | 1.000 | 6.7 | 0.0 | 6.7 |
| Hybrid + RRF | 0.219 | 0.903 | 0.779 | 0.824 | 0.824 | 0.968 | 6.6 | 0.0 | 6.6 |
| Hybrid + RRF + reranker | 0.206 | 0.855 | 0.685 | 0.731 | 0.738 | 0.903 | 7.1 | 0.7 | 7.9 |
| Query transformation + hybrid | 0.213 | 0.887 | 0.792 | 0.845 | 0.831 | 0.968 | 7.5 | 0.0 | 7.5 |
| Query transformation + hybrid + reranker | 0.206 | 0.855 | 0.685 | 0.731 | 0.738 | 0.903 | 7.9 | 0.8 | 8.8 |

MRR by category (fixed chunking):

| Category | Dense | BM25 | Hybrid+RRF |
|---|---|---|---|
| exact_keyword (6) | 0.92 | 1.00 | 1.00 |
| semantic (6) | 0.71 | 0.89 | 0.75 |
| technical_terminology (6) | 0.89 | 0.92 | 1.00 |
| multi_section (5) | 0.64 | 0.85 | 0.71 |
| similar_documents (5) | 0.80 | 0.90 | 0.90 |
| ambiguous (4) | 0.53 | 1.00 | 0.61 |
| insufficient_evidence (4) | n/a | n/a | n/a |

What can honestly be said from this:
* An independent BM25 retriever is wired correctly and is strong on exact codes/terms (as expected by construction of the hashing embedder, which is itself lexical).
* Hybrid linear/RRF recover most of BM25's recall while keeping the dense path; neither is shown to beat BM25-only here, and no conclusion about hybrid vs a real dense model can be drawn.
* On this tiny corpus `structure` chunking did **not** beat `fixed` on ranking metrics (more, smaller chunks); its benefit is section metadata and citations. Defaults therefore stay `fixed` and `dense`.
* The reranker row is a stand-in; the rerank latency is the plumbing cost only.

## 5. Not run / not verified
Real bge-small/bge-base embeddings (HuggingFace was blocked, so the bge-base comparison was **not** run); a real cross-encoder; real Atlas Vector Search (an emulator was used); any real LLM; the live evaluation; Docker image builds. Run `--mode live --only retrieval` against your own project to decide whether to enable `hybrid`, reranking or `structure` chunking.

## 6. Implemented vs optional
Implemented and tested: independent BM25, dense/bm25/hybrid modes, RRF and linear fusion, dedupe, structure chunking, metadata, duplicate detection, OCR (opt-in), embedding version tracking, re-embedding script, reranker (opt-in, tested with stand-in scorers), query transformation (opt-in), similarity floor, evaluation harness + dashboard. Not implemented: LLM-based query rewriting/HyDE, LLM-judged answer metrics, a shared (multi-worker) BM25 index, Atlas Search.
