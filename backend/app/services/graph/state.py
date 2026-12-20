"""The graph's state: one serializable dict that every node reads and updates.

Fields with a reducer (`Annotated[..., fn]`) are MERGED when nodes run in parallel or run again (the document and
web branches write at the same time; a second research round adds to the first round's evidence). All other
fields are simply replaced by the latest writer. Everything is plain JSON-like data (str, list, dict, bool,
float) so a checkpoint can store it; there are no model objects, callables or database handles in the state.
"""
from operator import add
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field


def evidence_key(item: dict) -> str:
    return f"web:{item.get('url')}" if item.get("source_type") == "web" else f"document:{item.get('chunk_id')}"


def merge_evidence(left: list[dict] | None, right: list[dict] | None) -> list[dict]:
    """Union of two evidence lists without duplicates (same chunk / same URL), keeping first-seen order."""
    seen, out = set(), []
    for item in [*(left or []), *(right or [])]:
        key = evidence_key(item)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def merge_unique(left: list[str] | None, right: list[str] | None) -> list[str]:
    return list(dict.fromkeys([*(left or []), *(right or [])]))


EvidenceQuality = Literal["unknown", "GOOD", "INSUFFICIENT", "CONFLICTING"]


class ResearchState(TypedDict, total=False):
    # --- input (set by the service, which has already verified ownership) -------------------------------
    question: str
    project_id: str  # a validated project of the signed-in user: the graph never chooses it
    session_id: str
    conversation_history: list[dict]  # [{"role": "user"|"assistant", "content": str}], this session only, bounded

    # --- analysis / routing ----------------------------------------------------------------------------
    research_plan: dict  # {"use_documents", "use_web", "needs_clarification", "time_sensitive", "source": "llm"|"heuristic"}
    search_query: str  # standalone version of the question; replaced by additional research
    use_documents: bool  # which retrieval nodes the NEXT step runs
    use_web: bool
    time_sensitive: bool
    docs_available: bool  # facts about the environment, not decisions
    web_available: bool
    searched_documents: bool
    searched_web: bool
    search_log: Annotated[list[str], merge_unique]  # "documents:<query>" / "web:<query>" already run (no repeats)

    # --- evidence ----------------------------------------------------------------------------------------
    document_results: Annotated[list[dict], merge_evidence]
    web_results: Annotated[list[dict], merge_evidence]
    combined_context: list[dict]
    evidence_quality: EvidenceQuality
    evaluation: dict  # {"missing", "next_query", "next_documents", "next_web"}: what a further round would do
    retry_count: int  # additional research rounds done so far (bounded by MAX_RESEARCH_ITERATIONS)
    limit_reached: bool  # evidence was still insufficient when the round limit was hit

    # --- answer ------------------------------------------------------------------------------------------
    llm_attempts: int  # answer generations so far (bounded by 1 + MAX_LLM_RETRIES)
    context_text: str
    candidate_sources: list[dict]  # numbered sources the model was shown; the ONLY things it may cite
    raw_answer: dict  # {"answer", "source_ids"} as the model returned them
    validation_errors: list[str]
    retry_generation: bool  # the validator asks for one more generation
    answer: str | None
    sources: list[dict]  # final citations, built from retrieved metadata

    # --- bookkeeping -------------------------------------------------------------------------------------
    errors: Annotated[list[dict], add]  # {"source", "message", "kind"}: user-safe, per failed branch
    warnings: Annotated[list[str], merge_unique]
    trace: Annotated[list[dict], add]  # {"step", "status", "detail"?}: high-level progress, never reasoning
    status: str
    failure: dict | None


# ---------------------------------------------------------------- structured LLM outputs ---
class QueryPlan(BaseModel):
    """What the query analyzer returns: which SOURCES to consult. It never runs anything itself."""

    use_documents: bool = Field(description="True if the question concerns the user's uploaded documents (explicitly, or as a follow-up about them).")
    use_web: bool = Field(description="True if the question needs current, recent or external information from the web.")
    time_sensitive: bool = Field(default=False, description="True if the answer depends on how recent the information is.")
    needs_clarification: bool = Field(default=False, description="True only if the question is too unclear to search for, even with the conversation so far.")
    clarification: str | None = Field(default=None, description="One short question to ask the user when needs_clarification is true.")
    standalone_question: str = Field(description="The question rewritten so it makes sense alone, using the conversation to resolve 'it', 'that', 'the paper'.")
    reason: str = Field(default="", description="One short sentence naming which sources are needed and why. No other reasoning.", max_length=200)


class EvidenceAssessment(BaseModel):
    quality: Literal["GOOD", "INSUFFICIENT", "CONFLICTING"] = Field(description="GOOD: enough to answer. INSUFFICIENT: missing or off-topic. CONFLICTING: sources disagree on a material point.")
    needs: Literal["documents", "web", "both", "none"] = Field(default="none", description="Where to look next if INSUFFICIENT.")
    suggested_query: str | None = Field(default=None, description="A better search query for the next round if INSUFFICIENT.")
    missing: str = Field(default="", description="What is missing, in a few words.", max_length=200)
