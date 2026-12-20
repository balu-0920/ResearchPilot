"""State and structured outputs of the agentic research graph.

`AgentState` extends the Phase 5 `ResearchState` (so the answer generator, citation builder and final validator
are reused unchanged) with what an agent loop needs: a plan, the next action, counters and claim verification
results. Everything is JSON-like data. It stores high-level information only (counts, step summaries); the model's
reasoning is never requested, kept or returned.
"""
from operator import add
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from app.services.graph.state import ResearchState, merge_unique

ActionName = Literal["document_search", "web_search", "web_fetch", "compare_evidence", "verify_claims", "answer"]


class AgentState(ResearchState, total=False):
    # --- plan and decisions ---------------------------------------------------------------
    current_goal: str
    sub_questions: list[str]
    verification_required: bool
    next_action: dict  # {"action", "query"?, "urls"?, "decided_by": "model"|"policy"}
    # --- tools -------------------------------------------------------------------------------
    tool_calls: Annotated[list[dict], add]  # [{"tool", "summary"}] what ran (no raw outputs)
    web_candidates: list[dict]  # search results the agent may fetch: [{"title","url","snippet","published_date"}]
    fetched_urls: Annotated[list[str], merge_unique]
    iteration_count: int
    tool_call_count: int
    web_search_count: int
    web_fetch_count: int
    # --- evidence and verification -----------------------------------------------------------------
    evidence_items: list[dict]  # normalised EvidenceItem view of combined_context
    comparison: dict  # {"agreements", "conflicts", "missing", "sources_compared"}
    compared_at: int  # evidence size when the sources were last compared
    assessed_count: int  # evidence size at the last model assessment (don't re-ask for the same evidence)
    last_assessment: dict  # that assessment: quality / needs / suggested / missing
    last_evaluation: str  # "<quality>:<evidence size>", to avoid repeating identical trace entries
    claims: list[dict]  # [{"text", "evidence_ids"}]
    verified_claims: list[dict]
    unverified_claims: list[dict]
    conflicting_claims: list[dict]
    verified_at: int  # evidence size when the claims were last verified
    agent_notes: list[str]  # extra instructions for the answer prompt (claim status, limits, structure)
    limit_reason: str | None  # "iterations" | "tool_calls" | None
    # The research trace is the inherited `trace` list ({"step": <action name>, "status", "summary"?, "detail"?}); the service numbers it.


# ------------------------------------------------------------------------- structured model outputs ---
class ResearchPlan(BaseModel):
    """What the planner returns: a goal, sub-questions and which sources to prefer. It never runs anything."""

    goal: str = Field(description="One sentence: what the user wants to find out.", max_length=300)
    sub_questions: list[str] = Field(default_factory=list, description="Up to 4 concrete sub-questions to research.", max_length=4)
    preferred_sources: list[Literal["documents", "web"]] = Field(default_factory=list, description="Where to look: the user's uploaded documents, the web, or both. Empty if no sources are needed.")
    verification_required: bool = Field(default=False, description="True if the answer makes factual claims that should be checked against the sources.")
    time_sensitive: bool = Field(default=False, description="True if the answer depends on how recent the information is.")
    needs_clarification: bool = Field(default=False, description="True only if the question is too unclear to research even with the conversation so far.")
    clarification: str | None = Field(default=None, description="One short question to ask when needs_clarification is true.")
    standalone_question: str = Field(description="The question rewritten so it makes sense alone, resolving 'it', 'that', 'the paper' from the conversation.")


class AgentAction(BaseModel):
    """The next step the agent wants to take. The graph validates it against the allowed actions and the limits."""

    action: ActionName = Field(description="The next tool to use, or 'answer' when the evidence is enough.")
    query: str | None = Field(default=None, description="Search query for document_search or web_search.")
    urls: list[str] = Field(default_factory=list, description="For web_fetch: URLs copied exactly from the candidate list.", max_length=5)


class ClaimDraft(BaseModel):
    text: str = Field(description="One specific factual claim that an answer to the question would rely on.", max_length=300)
    evidence_ids: list[str] = Field(default_factory=list, description="Ids of the evidence items that you believe support it (copy exactly).")


class ClaimList(BaseModel):
    claims: list[ClaimDraft] = Field(default_factory=list, max_length=6)
