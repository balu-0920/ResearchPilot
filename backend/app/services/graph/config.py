"""Limits of one research run, taken from Settings (MAX_RESEARCH_ITERATIONS, MAX_LLM_RETRIES, ...)."""
from dataclasses import dataclass

from app.core.config import Settings


@dataclass(frozen=True)
class GraphConfig:
    max_research_iterations: int  # extra retrieval rounds after the first one
    max_llm_retries: int  # extra answer generations after the first one
    step_timeout_seconds: float
    max_sessions: int  # checkpointed sessions kept in memory

    @property
    def recursion_limit(self) -> int:
        """Hard stop for the graph itself, independent of the counters above (defence against a routing bug).

        One round is at most ~6 steps (route, retrieve, combine, evaluate, additional research), plus the
        analyzer and the generate/cite/validate loop for each allowed generation.
        """
        return 6 * (self.max_research_iterations + 1) + 4 * (self.max_llm_retries + 1) + 6

    @classmethod
    def from_settings(cls, s: Settings) -> "GraphConfig":
        return cls(s.max_research_iterations, s.max_llm_retries, s.research_step_timeout_seconds, s.research_checkpoint_max_sessions)
