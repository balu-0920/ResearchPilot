from dataclasses import dataclass, field
from typing import Literal

ResearchMode = Literal["auto", "documents", "web", "both"]


@dataclass(frozen=True)
class ResearchSource:
    """One citation target. Built only from retrieved metadata (MongoDB chunks or search/page results)."""

    index: int
    type: Literal["document", "web"]
    title: str
    # document sources
    document_id: str | None = None
    chunk_id: str | None = None
    filename: str | None = None
    page: int | None = None
    score: float | None = None
    # web sources
    url: str | None = None
    domain: str | None = None
    published_date: str | None = None
    retrieved_at: str | None = None
    snippet: str | None = None

    def to_dict(self) -> dict:
        """What is returned to clients and stored with the answer: only the fields that apply to this type."""
        base = {"index": self.index, "type": self.type, "title": self.title}
        if self.type == "document":
            return {
                **base,
                "document_id": self.document_id,
                "chunk_id": self.chunk_id,
                "filename": self.filename,
                "page": self.page,
                "score": round(self.score, 4) if self.score is not None else None,
                "snippet": self.snippet,  # short excerpt of the retrieved passage, for the UI's source preview
            }
        return {
            **base,
            "url": self.url,
            "domain": self.domain,
            "published_date": self.published_date,
            "retrieved_at": self.retrieved_at,
            "snippet": self.snippet,
        }


@dataclass
class ResearchResult:
    answer: str
    sources: list[ResearchSource]
    mode: ResearchMode
    answered_from_sources: bool = True
    search_query: str = ""
    warnings: list[str] = field(default_factory=list)
    document_count: int = 0  # how many document passages / web pages were retrieved (diagnostics)
    web_count: int = 0
    trace: list[dict] = field(default_factory=list)  # high-level research steps (auto mode only)
    run_id: str | None = None
    metadata: dict = field(default_factory=dict)  # {iterations, tool_calls, sources_used}
