from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.messages import TraceStep
from app.schemas.rag import SourceRef

Mode = Literal["auto", "documents", "web", "both"]


def _strip(v: str) -> str:
    v = v.strip()
    if not v:
        raise ValueError("Must not be blank")
    return v


class WebSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=400)
    max_results: int | None = Field(None, ge=1, le=10)  # capped again by MAX_SEARCH_RESULTS

    _strip_query = field_validator("query")(_strip)


class WebSearchResultOut(BaseModel):
    title: str
    url: str
    snippet: str
    source: str
    published_date: str | None = None


class WebSearchResponse(BaseModel):
    query: str
    results: list[WebSearchResultOut]


class ResearchQueryRequest(BaseModel):
    session_id: str
    question: str = Field(..., min_length=1, max_length=20000)
    mode: Mode = "auto"  # automatic: LangGraph picks the sources; "documents" / "web" / "both" force the Phase 4 pipeline

    _strip_question = field_validator("question")(_strip)


class WebQueryRequest(BaseModel):
    session_id: str | None = None  # optional: when given, that session's recent messages resolve follow-ups
    question: str = Field(..., min_length=1, max_length=20000)

    _strip_question = field_validator("question")(_strip)


class ResearchMetadata(BaseModel):
    iterations: int = 0
    tool_calls: int = 0
    sources_used: int = 0
    duration_ms: int | None = Field(None, description="Wall-clock time of the research run")
    llm_calls: int | None = Field(None, description="Number of model calls the run made")


class ResearchQueryResponse(BaseModel):
    answer: str
    sources: list[SourceRef]
    mode: Mode
    answered_from_sources: bool
    session_id: str | None = None
    warnings: list[str] = Field(default_factory=list)
    research_trace: list[TraceStep] = Field(default_factory=list)
    metadata: ResearchMetadata = Field(default_factory=ResearchMetadata)
