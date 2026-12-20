from pydantic import BaseModel, Field


class RunCounts(BaseModel):
    total: int = 0
    completed: int = 0
    failed: int = 0
    success_rate: float | None = Field(None, description="completed / (completed + failed); null until a run has finished")


class SourceUsage(BaseModel):
    document_sources: int = Field(0, description="Document passages cited, summed over completed runs")
    web_sources: int = Field(0, description="Web pages cited, summed over completed runs")
    runs_using_documents: int = 0
    runs_using_web: int = 0


class ProjectAnalytics(BaseModel):
    """Lightweight operational statistics for ONE project (only the owner can read them). Counts and averages only."""

    documents: int
    documents_ready: int
    documents_failed: int
    sessions: int
    research_runs: RunCounts
    avg_duration_ms: float | None = Field(None, description="Average duration of completed runs")
    avg_sources_per_query: float | None = None
    avg_iterations: float | None = None
    avg_tool_calls: float | None = None
    source_usage: SourceUsage
