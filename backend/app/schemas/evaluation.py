from typing import Any

from pydantic import BaseModel, Field


class MetricValue(BaseModel):
    mean: float | None = Field(None, description="Average over the cases that produced a value (0..1 for rates)")
    n: int = Field(0, description="Number of cases behind the average")


class EvaluationReport(BaseModel):
    """The latest internal benchmark report. Always includes the notice and the environment it ran in."""

    generated_at: str
    notice: str
    environment: dict[str, str]
    caveats: list[str]
    rag: dict[str, Any] | None = None
    agent: dict[str, Any] | None = None
    retrieval: dict[str, Any] | None = Field(None, description="Retrieval benchmark: 7 configurations x chunking strategies on one labelled dataset")
