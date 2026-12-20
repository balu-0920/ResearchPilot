from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class SourceRef(BaseModel):
    """A citation target, derived by the backend from retrieved chunks / search results (never from model output).

    `type` says which fields apply: "document" -> document_id, chunk_id, filename, page, score;
    "web" -> url, domain, published_date, retrieved_at, snippet. Messages stored before Phase 4 have no type
    and are documents.
    """

    index: int
    type: Literal["document", "web"] = "document"
    title: str | None = None
    document_id: str | None = None
    chunk_id: str | None = None
    filename: str | None = None
    page: int | None = None
    score: float | None = None
    url: str | None = None
    domain: str | None = None
    published_date: str | None = None
    retrieved_at: str | None = None
    snippet: str | None = None


class RagQueryRequest(BaseModel):
    session_id: str | None = None  # when given, the session's history is used to resolve follow-ups
    question: str = Field(..., min_length=1, max_length=20000)
    debug: bool = False  # honoured only when the server runs with RAG_DEBUG=true

    @field_validator("question")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Question must not be blank")
        return v


class RagQueryResponse(BaseModel):
    answer: str
    sources: list[SourceRef]
    answered_from_documents: bool
    session_id: str | None = None
    debug: dict[str, Any] | None = None
