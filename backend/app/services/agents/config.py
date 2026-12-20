"""Limits of one agent run, taken from Settings. Everything the agent may do is bounded by these numbers."""
from dataclasses import dataclass

from app.core.config import Settings


@dataclass(frozen=True)
class AgentConfig:
    max_iterations: int  # decision cycles
    max_tool_calls: int  # all tool executions
    max_web_searches: int
    max_web_fetches: int
    max_llm_retries: int
    max_search_results: int  # results one web search may return
    max_content_per_page: int  # characters kept per fetched page
    document_top_k: int  # chunks one document search may return
    step_timeout_seconds: float
    max_sessions: int

    @property
    def recursion_limit(self) -> int:
        """Hard stop for the graph, independent of the counters: ~3 steps per cycle, plus the answer/validate loop."""
        return 3 * (self.max_iterations + 1) + 4 * (self.max_llm_retries + 1) + 12

    @classmethod
    def from_settings(cls, s: Settings) -> "AgentConfig":
        return cls(
            max_iterations=s.max_agent_iterations, max_tool_calls=s.max_tool_calls, max_web_searches=s.max_web_searches,
            max_web_fetches=s.max_web_fetches, max_llm_retries=s.max_llm_retries, max_search_results=s.max_search_results,
            max_content_per_page=s.max_content_per_page, document_top_k=s.top_k,
            step_timeout_seconds=s.research_step_timeout_seconds, max_sessions=s.research_checkpoint_max_sessions,
        )
