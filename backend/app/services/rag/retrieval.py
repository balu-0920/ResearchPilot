"""Step 8 (database side, no LangChain): question -> retrieval engine -> top-k chunks of ONE project.

The engine (services/retrieval/) runs the configured strategy: dense vector search, independent BM25, or both fused with RRF,
with optional query transformation and cross-encoder reranking. This module keeps the original, stable entry point
`retrieve_chunks` and the `RetrievedChunk` shape, so the LangChain retriever, the graph and the agent tools are unchanged.
"""
import logging
from dataclasses import dataclass, field

from bson import ObjectId
from pymongo.database import Database

from app.core import telemetry
from app.core.config import Settings
from app.services.rag.embeddings import Embedder
from app.services.retrieval.engine import RetrievalResult, retrieve
from app.services.retrieval.types import Candidate

logger = logging.getLogger("researchpilot.retrieval")


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    project_id: str
    filename: str
    page: int | None
    chunk_index: int
    text: str
    score: float  # relevance shown to the user: dense similarity when the dense retriever found it, else normalised BM25
    section: str | None = None
    title: str | None = None
    retrieval: dict = field(default_factory=dict)  # which retrievers found it, their ranks, fused / rerank scores (no text)


def to_chunk(c: Candidate, bm25_max: float) -> RetrievedChunk:
    score = c.dense_score if c.dense_score is not None else ((c.bm25_score or 0.0) / bm25_max if bm25_max else 0.0)
    return RetrievedChunk(
        chunk_id=c.chunk_id, document_id=c.document_id, project_id=c.project_id, filename=c.filename, page=c.page,
        chunk_index=c.chunk_index, text=c.text, score=float(score), section=c.section, title=c.title,
        retrieval={"found_by": c.sources, "dense_rank": c.dense_rank, "bm25_rank": c.bm25_rank,
                   "fused_score": c.fused_score, "rerank_score": c.rerank_score},
    )


def retrieve_with_trace(db: Database, embedder: Embedder, settings: Settings, project_id: ObjectId, query: str,
                        top_k: int | None = None) -> tuple[list[RetrievedChunk], RetrievalResult]:
    with telemetry.timed("retrieval"):
        result = retrieve(db, embedder, settings, project_id, query, top_k)
    bm25_max = max((c.bm25_score or 0.0 for c in result.candidates), default=0.0)
    chunks = [to_chunk(c, bm25_max) for c in result.candidates]
    t = result.trace
    logger.info("retrieval", extra={"mode": t.mode, "queries": len(t.queries), "returned": len(chunks), "dense": t.candidates_dense,
                                    "bm25": t.candidates_bm25, "rerank": t.rerank_status, "fallbacks": t.fallbacks,
                                    "total_ms": round(t.timings.total_ms, 1)})
    return chunks, result


def retrieve_chunks(db: Database, embedder: Embedder, settings: Settings, project_id: ObjectId, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
    """The caller must already have verified that the user owns `project_id`."""
    return retrieve_with_trace(db, embedder, settings, project_id, query, top_k)[0]
