"""The common candidate structure every retriever returns, so results from different retrievers can be compared and fused."""
from dataclasses import dataclass, field


@dataclass
class Candidate:
    chunk_id: str
    document_id: str
    project_id: str
    filename: str
    page: int | None
    chunk_index: int
    text: str
    section: str | None = None
    title: str | None = None
    # per-retriever evidence; None = that retriever did not return the chunk
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    from_queries: list[str] = field(default_factory=list)  # which (sub)queries found it; always derived from the user's question

    @property
    def sources(self) -> list[str]:
        return [n for n, v in (("dense", self.dense_rank), ("bm25", self.bm25_rank)) if v is not None]


@dataclass
class StageTimings:
    dense_ms: float = 0.0
    bm25_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0


@dataclass
class RetrievalTrace:
    """What the engine did for one question (no document text): used by logs, analytics and the evaluation."""
    mode: str
    queries: list[str]
    fusion: str | None = None
    reranked: bool = False
    rerank_status: str = "off"          # off | applied | skipped_unavailable | skipped_timeout | skipped_error
    fallbacks: list[str] = field(default_factory=list)   # e.g. "bm25_unavailable -> dense"
    timings: StageTimings = field(default_factory=StageTimings)
    candidates_dense: int = 0
    candidates_bm25: int = 0
