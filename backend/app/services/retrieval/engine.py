"""The retrieval engine: orchestrates query transformation, the independent retrievers, fusion, dedupe and reranking.

Callers go through `rag.retrieval.retrieve_chunks`; this module returns the full trace as well (used by the evaluation).
The caller must already have verified that the user owns `project_id`; every retriever filters on it.
"""
import logging
import time
from dataclasses import dataclass

from bson import ObjectId
from pymongo.database import Database

from app.core import telemetry
from app.core.config import Settings
from app.services.rag import vector_store
from app.services.rag.embeddings import Embedder
from app.services.rag.errors import EmbeddingError, VectorSearchError
from app.services.rag.ranking import drop_near_duplicates
from app.services.retrieval import bm25 as bm25_mod
from app.services.retrieval import fusion
from app.services.retrieval.query import TransformedQuery, transform_query
from app.services.retrieval.reranker import RerankUnavailable, get_reranker
from app.services.retrieval.types import Candidate, RetrievalTrace

logger = logging.getLogger("researchpilot.retrieval")
ORIGINAL_QUERY_WEIGHT = 2.0  # the user's own wording counts double next to generated sub-queries


@dataclass
class RetrievalResult:
    candidates: list[Candidate]
    trace: RetrievalTrace


def dense_candidates(db: Database, embedder: Embedder, settings: Settings, project_id: ObjectId, query: str, pool: int) -> list[Candidate]:
    """Dense vector retrieval only (MongoDB Atlas $vectorSearch filtered by project)."""
    raw = vector_store.search(db, settings, project_id, embedder.embed_query(query), pool)
    out: list[Candidate] = []
    for doc in raw:
        if doc.get("project_id") != project_id:  # defence in depth on top of the filter
            continue
        score = float(doc.get("score", 0.0))
        if score < settings.min_similarity:
            continue
        meta = doc.get("metadata") or {}
        out.append(Candidate(
            chunk_id=str(doc["_id"]), document_id=str(doc["document_id"]), project_id=str(doc["project_id"]),
            filename=meta.get("filename", "unknown"), page=meta.get("page"), chunk_index=int(doc.get("chunk_index", 0)),
            text=doc["text"], section=meta.get("section"), title=meta.get("title"), dense_score=score,
        ))
    out.sort(key=lambda c: -(c.dense_score or 0.0))
    for rank, c in enumerate(out, start=1):
        c.dense_rank = rank
    return out


def bm25_candidates(db: Database, settings: Settings, project_id: ObjectId, query: str, pool: int) -> list[Candidate]:
    """Independent BM25 keyword retrieval over every chunk of the project."""
    return bm25_mod.Bm25Retriever(db, settings.bm25_k1, settings.bm25_b, settings.bm25_max_chunks).retrieve(project_id, query, pool)


def _transform(settings: Settings, query: str) -> TransformedQuery:
    return transform_query(query, expand=settings.query_expansion, multi=settings.query_multi,
                           max_subqueries=settings.query_max_subqueries, extra_glossary=settings.query_glossary)


def retrieve(db: Database, embedder: Embedder, settings: Settings, project_id: ObjectId, query: str, top_k: int | None = None) -> RetrievalResult:
    t_start = time.perf_counter()
    k = top_k or settings.top_k
    mode = settings.retrieval_mode
    tq = _transform(settings, query)
    queries = tq.all_queries
    pool = min(100, max(k * settings.retrieval_candidate_factor, settings.rerank_candidates if settings.rerank_enabled else 0))
    trace = RetrievalTrace(mode=mode, queries=queries, fusion=settings.hybrid_fusion if mode == "hybrid" else None)
    tm = trace.timings

    per_query: list[tuple[list[Candidate], float]] = []
    for qi, q in enumerate(queries):
        qweight = ORIGINAL_QUERY_WEIGHT if qi == 0 and len(queries) > 1 else 1.0
        dense: list[Candidate] = []
        keyword: list[Candidate] = []
        if mode in ("dense", "hybrid"):
            t0 = time.perf_counter()
            try:
                dense = dense_candidates(db, embedder, settings, project_id, q, pool)
            except (VectorSearchError, EmbeddingError):
                if mode == "dense":
                    raise  # dense-only keeps its original contract: the caller reports that search is unavailable
                trace.fallbacks.append("dense_unavailable -> bm25")
            if settings.retrieval_min_dense_score > 0:  # optional similarity floor (0 = off); applies to dense candidates only
                dense = [c for c in dense if (c.dense_score or 0.0) >= settings.retrieval_min_dense_score]
            tm.dense_ms += (time.perf_counter() - t0) * 1000
        if mode in ("bm25", "hybrid"):
            t0 = time.perf_counter()
            try:
                keyword = bm25_candidates(db, settings, project_id, q, pool)
            except bm25_mod.Bm25Unavailable as exc:
                if mode == "bm25":
                    trace.fallbacks.append("bm25_unavailable -> dense")
                    logger.warning("bm25 unavailable, falling back to dense", extra={"reason": str(exc)[:80]})
                    dense = dense_candidates(db, embedder, settings, project_id, q, pool)
                else:
                    trace.fallbacks.append("bm25_unavailable -> dense")
            tm.bm25_ms += (time.perf_counter() - t0) * 1000
        for c in (*dense, *keyword):
            c.from_queries = [q]
        trace.candidates_dense += len(dense)
        trace.candidates_bm25 += len(keyword)

        t0 = time.perf_counter()
        if dense and keyword:
            if settings.hybrid_fusion == "linear":
                fused = fusion.linear([(dense, settings.hybrid_dense_weight), (keyword, settings.hybrid_bm25_weight)], ["dense_score", "bm25_score"])
            else:
                fused = fusion.rrf([(dense, settings.hybrid_dense_weight), (keyword, settings.hybrid_bm25_weight)], settings.rrf_k)
        else:
            fused = dense or keyword
            for c in fused:
                c.fused_score = c.fused_score if c.fused_score is not None else 1 / (settings.rrf_k + (c.dense_rank or c.bm25_rank or 1))
        tm.fusion_ms += (time.perf_counter() - t0) * 1000
        per_query.append((fused, qweight))

    t0 = time.perf_counter()
    ranked = per_query[0][0] if len(per_query) == 1 else fusion.rrf(per_query, settings.rrf_k)
    if settings.retrieval_dedupe:
        ranked = drop_near_duplicates(ranked)
    tm.fusion_ms += (time.perf_counter() - t0) * 1000

    if settings.rerank_enabled and ranked:
        t0 = time.perf_counter()
        head = ranked[: settings.rerank_candidates]
        try:
            reranked = get_reranker(settings.rerank_model, settings.rerank_batch_size, settings.rerank_timeout_seconds).rerank(tq.original, head)
            ranked = reranked + ranked[settings.rerank_candidates:]
            trace.reranked, trace.rerank_status = True, "applied"
        except RerankUnavailable as exc:
            trace.rerank_status = exc.status  # keep the fused order
            trace.fallbacks.append(f"rerank {exc.status}")
        tm.rerank_ms = (time.perf_counter() - t0) * 1000

    tm.total_ms = (time.perf_counter() - t_start) * 1000
    return RetrievalResult(candidates=ranked[:k], trace=trace)
