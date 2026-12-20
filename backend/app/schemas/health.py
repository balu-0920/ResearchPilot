from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Liveness: the process is up and MongoDB answers."""

    status: Literal["ok", "degraded"] = Field(..., examples=["ok"])
    database: Literal["connected", "unavailable"] = Field(..., examples=["connected"])
    version: str = Field(..., examples=["1.0.0"])


class ReadinessCheck(BaseModel):
    status: Literal["ok", "unavailable", "not_configured"]
    detail: str | None = None


class ReadinessResponse(BaseModel):
    """Readiness: critical dependencies (database, vector index, embeddings) and optional services (LLM, web search).
    Only booleans and short status words are reported, never configuration values or secrets."""

    status: Literal["ready", "not_ready"]
    version: str
    environment: Literal["development", "testing", "production"]
    checks: dict[str, ReadinessCheck]
