"""Conditional edges: pure functions that read the state and return the NEXT node name(s).

They never call tools or models. Returning a list sends the run down several branches at once (parallel).
"""
from app.services.graph.config import GraphConfig
from app.services.graph.state import ResearchState

ANSWER = "answer_generator"
END_NODE = "__end__"


def _retrieval_targets(state: ResearchState) -> list[str]:
    out = []
    if state.get("use_documents"):
        out.append("document_retrieval")
    if state.get("use_web"):
        out.append("web_research")
    return out


def route_after_analysis(state: ResearchState) -> str | list[str]:
    targets = _retrieval_targets(state)
    if targets:
        return targets  # both -> run in parallel; the web branch never waits for the documents
    if (state.get("research_plan") or {}).get("needs_clarification"):
        return "clarify"
    return ANSWER  # no source needed (or none available): answer directly


def make_route_after_evaluation(cfg: GraphConfig):
    def route_after_evaluation(state: ResearchState) -> str:
        ev = state.get("evaluation") or {}
        more = state.get("evidence_quality") == "INSUFFICIENT" and (ev.get("next_documents") or ev.get("next_web"))
        if more and state.get("retry_count", 0) < cfg.max_research_iterations:
            return "additional_research"
        return ANSWER

    return route_after_evaluation


def route_after_additional(state: ResearchState) -> str | list[str]:
    return _retrieval_targets(state) or ANSWER


def route_after_generation(state: ResearchState) -> str:
    return END_NODE if state.get("failure") else "citation_builder"


def route_after_validation(state: ResearchState) -> str:
    return ANSWER if state.get("retry_generation") else END_NODE
