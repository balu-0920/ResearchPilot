from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.rag import SourceRef


class MessageCreate(BaseModel):
    """Clients can only submit user messages; role is set by the service."""

    content: str = Field(..., min_length=1, max_length=20000)
    # Which sources to research: the user's documents (default, as before), the web, or both.
    mode: Literal["auto", "documents", "web", "both"] = "documents"

    @field_validator("content")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Message must not be blank")
        return v


class TraceStep(BaseModel):
    """One high-level research step. Phase 5 steps are named (`step` is a string); agent steps are numbered and carry
    an `action` and a one-sentence `summary`. Never model reasoning."""

    step: int | str
    status: str | None = None
    detail: str | None = None
    action: str | None = None
    summary: str | None = None


class ResearchStats(BaseModel):
    """Safe summary shown under an answer: how many sources, how many research steps, how long it took."""

    sources_used: int = 0
    steps: int = 0
    duration_ms: int | None = None


class MessageResponse(BaseModel):
    id: str
    session_id: str
    role: Literal["user", "assistant", "system"]
    content: str
    created_at: datetime
    sources: list[SourceRef] = Field(default_factory=list)
    research_trace: list[TraceStep] = Field(default_factory=list)
    research_stats: ResearchStats | None = None


class ChatExchangeResponse(BaseModel):
    """Result of sending a chat message: the stored question and, if generation worked, the answer."""

    user_message: MessageResponse
    assistant_message: MessageResponse | None = None
    research_trace: list[TraceStep] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)  # e.g. "2 web pages couldn't be read" (the answer still exists)
    error: str | None = None  # why no answer was produced (the question itself is still saved)
