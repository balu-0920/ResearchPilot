"""The agent's decision policy: which actions are allowed right now, and which one is the default.

Pure functions of the state and the limits, so they are easy to test. The model may choose among the *allowed* actions
(see nodes.agent), but it can never choose one the limits, the available sources or the evidence rule out.
"""
from app.services.agents.config import AgentConfig
from app.services.agents.evidence import evidence_items, source_key


def search_key(source: str, query: str) -> str:
    return f"{source}:{' '.join(query.lower().split())}"


def evidence_count(state: dict) -> int:
    return len(state.get("combined_context", []))


def unfetched(state: dict) -> list[dict]:
    done = set(state.get("fetched_urls", []))
    return [c for c in state.get("web_candidates", []) if c["url"] not in done]


def limit_reached(state: dict, cfg: AgentConfig) -> str | None:
    if state.get("iteration_count", 0) >= cfg.max_iterations:
        return "iterations"
    if state.get("tool_call_count", 0) >= cfg.max_tool_calls:
        return "tool_calls"
    return None


def budget(state: dict, cfg: AgentConfig) -> dict:
    return {
        "iterations": cfg.max_iterations - state.get("iteration_count", 0),
        "tool_calls": cfg.max_tool_calls - state.get("tool_call_count", 0),
        "web_searches": cfg.max_web_searches - state.get("web_search_count", 0),
        "web_fetches": cfg.max_web_fetches - state.get("web_fetch_count", 0),
    }


def allowed_actions(state: dict, cfg: AgentConfig) -> list[str]:
    out = ["answer"]
    if limit_reached(state, cfg):
        return out
    b = budget(state, cfg)
    if state.get("docs_available"):
        out.append("document_search")
    if state.get("web_available") and b["web_searches"] > 0:
        out.append("web_search")
    if state.get("web_available") and b["web_fetches"] > 0 and unfetched(state):
        out.append("web_fetch")
    n = evidence_count(state)
    if len({source_key(i) for i in evidence_items(state.get("combined_context", []))}) >= 2 and state.get("compared_at") != n:
        out.append("compare_evidence")
    if n and state.get("verified_at") != n:
        out.append("verify_claims")
    return out


def _search(action: str, query: str, purpose: str) -> dict:
    return {"action": action, "query": query, "purpose": purpose}


def default_action(state: dict, cfg: AgentConfig, max_pages: int) -> dict:
    """The next step if nobody overrides it. Follows the examples in the spec: documents for the user's files, web for
    current information, fetch promising pages, compare when several sources exist, search again for what is missing,
    verify the key claims, then answer."""
    allowed = allowed_actions(state, cfg)
    if allowed == ["answer"]:
        return {"action": "answer"}
    plan = state.get("research_plan") or {}
    prefer = plan.get("preferred_sources", [])
    tried = set(state.get("search_log", []))
    q = state["search_query"]

    def fresh(source: str, query: str) -> bool:
        return search_key(source, query) not in tried

    # 1. first look in each preferred source
    if "documents" in prefer and "document_search" in allowed and fresh("documents", q):
        return _search("document_search", q, "initial")
    if "web" in prefer and "web_search" in allowed and fresh("web", q):
        return _search("web_search", q, "initial")
    # 2. read the most promising search results
    if "web_fetch" in allowed:
        urls = [c["url"] for c in unfetched(state)][: max(1, min(max_pages, budget(state, cfg)["web_fetches"]))]
        return {"action": "web_fetch", "urls": urls}
    # 3. the evaluation found the evidence insufficient: search again where it says to
    ev = state.get("evaluation") or {}
    if state.get("evidence_quality") == "INSUFFICIENT":
        nq = ev.get("next_query") or q
        if ev.get("next_documents") and "document_search" in allowed and fresh("documents", nq):
            return _search("document_search", nq, "insufficient")
        if ev.get("next_web") and "web_search" in allowed and fresh("web", nq):
            return _search("web_search", nq, "insufficient")
    if evidence_count(state) == 0:  # nothing yet: any source that hasn't been tried
        if "web_search" in allowed and fresh("web", q):
            return _search("web_search", q, "insufficient")
        if "document_search" in allowed and fresh("documents", q):
            return _search("document_search", q, "insufficient")
    # 4. several sources: compare them
    if "compare_evidence" in allowed:
        return {"action": "compare_evidence"}
    # 5. a sub-question has no evidence yet: search for it
    for sq in (state.get("comparison") or {}).get("missing", []):
        if "document_search" in allowed and "documents" in prefer and fresh("documents", sq):
            return _search("document_search", sq, "missing")
        if "web_search" in allowed and fresh("web", sq):
            return _search("web_search", sq, "missing")
    # 6. check the key claims before answering
    if state.get("verification_required") and "verify_claims" in allowed:
        return {"action": "verify_claims"}
    return {"action": "answer"}
