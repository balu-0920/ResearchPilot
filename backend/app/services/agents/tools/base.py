"""Shared pieces of the agent's tools: the per-run context, the structured result and error mapping.

Tools are LangChain `StructuredTool`s. The model never supplies a project id or a URL it invented: the project is
bound in the `ToolContext` (verified against the user before the run), and web_fetch may only fetch URLs that an
earlier web_search of this run returned.
"""
from dataclasses import dataclass, field
from typing import Any, Callable

from bson import ObjectId
from pydantic import BaseModel, ConfigDict, Field
from pymongo.database import Database

from app.core.config import Settings
from app.core.exceptions import DomainError, RateLimitedError, ServiceUnavailableError
from app.db.mongo import PROJECTS
from app.services.agents.config import AgentConfig
from app.services.rag.embeddings import Embedder
from app.services.web.rate_limit import RateLimiter
from app.services.web.service import WebResearchService


class ToolInput(BaseModel):
    """Base of every tool's arguments: unknown arguments (for example a project id) are rejected, not ignored."""

    model_config = ConfigDict(extra="forbid")


class ToolError(BaseModel):
    message: str  # user-safe
    kind: str = "upstream"  # rate_limited | unavailable | invalid | upstream
    retry_after: int | None = None


class ToolOutput(BaseModel):
    """What every tool returns. `data` holds the structured result; `summary` is one plain sentence for the trace."""

    tool: str
    ok: bool = True
    summary: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    error: ToolError | None = None

    @classmethod
    def failure(cls, tool: str, exc: Exception, fallback: str) -> "ToolOutput":
        """Failures become data, never exceptions, so the graph can route around them. Raw error text is not exposed."""
        kind = "rate_limited" if isinstance(exc, RateLimitedError) else "unavailable" if isinstance(exc, ServiceUnavailableError) else "upstream"
        message = exc.message if isinstance(exc, DomainError) else fallback
        return cls(tool=tool, ok=False, summary=message, error=ToolError(message=message, kind=kind, retry_after=getattr(exc, "retry_after", None)))


@dataclass
class ToolContext:
    """Everything a tool may touch. Built per request by the service, after project ownership is verified."""

    db: Database
    embedder: Embedder
    settings: Settings
    web_service: WebResearchService | None
    project_id: ObjectId
    user_id: ObjectId
    config: AgentConfig
    limiter: RateLimiter | None = None
    on_stage: Callable[[str], None] | None = None
    # Refreshed by the registry before each call (read-only inputs, so tools stay pure functions of args + context):
    evidence: list[dict] = field(default_factory=list)
    candidates: dict[str, dict] = field(default_factory=dict)  # url -> search result the agent is allowed to fetch
    sub_questions: list[str] = field(default_factory=list)

    @property
    def web_available(self) -> bool:
        return self.web_service is not None and self.web_service.configured

    def authorize(self) -> None:
        """Project ownership, re-checked at the tool layer: a tool can never run on a project the user doesn't own."""
        if self.db[PROJECTS].count_documents({"_id": self.project_id, "user_id": self.user_id}) != 1:
            from app.core.exceptions import NotFoundError

            raise NotFoundError("Project not found")


def clean_query(query: str, limit: int = 400) -> str:
    from app.core.exceptions import InvalidInputError

    q = " ".join((query or "").split())
    if not q:
        raise InvalidInputError("The search query must not be empty.")
    return q[:limit]
