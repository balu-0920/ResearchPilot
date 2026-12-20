"""Nodes of the agentic research graph.

    plan -> agent (decide) -> execute_tool -> evaluate -> agent ... -> finalize -> answer_generator -> citation_builder -> final_validator

Each node reads the state and returns a partial update. The answer, citation and validation nodes are the Phase 5 ones
(`app.services.graph.nodes`), reused unchanged, so answers are grounded and cited exactly as before.
The agent only ever *chooses* an action; `execute_tool` runs it through the tool registry, which enforces the schemas,
the project binding and the limits. Trace entries hold step names, counts and one plain sentence, never reasoning.
"""
import logging
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Callable

from bson import ObjectId
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import ValidationError
from pymongo.database import Database

from app.core.config import Settings
from app.db.mongo import DOCUMENTS
from app.services.agents.config import AgentConfig
from app.services.agents.evidence import coverage, evidence_items, sentences, tokens
from app.services.agents.policy import allowed_actions, budget, default_action, limit_reached, search_key, unfetched
from app.services.agents.prompts import ACTION_PROMPT, CLAIMS_PROMPT, PLANNER_PROMPT, STRUCTURE_NOTE
from app.services.agents.state import AgentAction, AgentState, ClaimList, ResearchPlan
from app.services.agents.tools import ACTION_TO_TOOL, ToolRegistry
from app.services.agents.tools.source_verify import ClaimInput
from app.services.graph.config import GraphConfig
from app.services.graph.nodes import GraphDeps, _structured_call, build_nodes
from app.services.graph.prompts import DEFAULT_CLARIFICATION, EVALUATOR_PROMPT
from app.services.graph.state import EvidenceAssessment
from app.services.guardrails import sanitize_untrusted
from app.services.graph.utils import clean_query, current_year, digest, heuristic_plan, history_to_messages, step
from app.services.rag.embeddings import Embedder
from app.services.rag.pipeline import emit
from app.services.web.service import WebResearchService

logger = logging.getLogger("researchpilot.agent")

_STAGE = {"document_search": "searching_documents", "web_search": "searching_web", "web_fetch": "reading_sources",
          "compare_evidence": "comparing", "verify_claims": "verifying_claims"}


@dataclass
class AgentDeps:
    """Everything the nodes need from the outside world. Built per request by the service."""

    db: Database
    embedder: Embedder
    model: BaseChatModel | None
    settings: Settings
    web_service: WebResearchService | None
    config: AgentConfig
    user_id: ObjectId
    project_id: ObjectId
    registry: ToolRegistry
    on_event: Callable[[str], None] | None = None
    today: str = ""


def _plan_summary(preferred: list[str]) -> str:
    if not preferred:
        return "Determined that no sources were needed"
    names = " and ".join("document" if p == "documents" else "web" for p in preferred)
    return f"Determined that {names} research {'were' if len(preferred) > 1 else 'was'} useful"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def combine(state: dict) -> list[dict]:
    docs = sorted(state.get("document_results", []), key=lambda e: -(e.get("score") or 0))
    return [*docs, *state.get("web_results", [])]


def evidence_lines(evidence: list[dict], per_item: int = 350) -> str:
    """Numbered-by-id excerpts for the claim extractor: the ids are the retrieved ones."""
    out = []
    for it in evidence_items(evidence):
        kind = f"web | {sanitize_untrusted(it.title, it.source_type)}" if it.source_type == "web" else f"document | {sanitize_untrusted(it.title, it.source_type)}"
        out.append(f"[{it.id}] {kind}\n{sanitize_untrusted(' '.join(it.content.split())[:per_item], it.source_type)}")
    return "\n\n".join(out)


def heuristic_claims(question: str, evidence: list[dict], limit: int = 4) -> list[dict]:
    """Claims when the model can't list any: the passage sentence closest to the question, per evidence item."""
    qt, claims = tokens(question), []
    for it in evidence_items(evidence)[:limit]:
        best = max(sentences(it.content), key=lambda s: coverage(qt, tokens(s)), default="")
        if best:
            claims.append({"text": best[:300], "evidence_ids": [it.id]})
    return claims


def build_agent_nodes(d: AgentDeps) -> dict[str, Callable[[AgentState], dict]]:
    cfg, settings = d.config, d.settings
    reused = build_nodes(GraphDeps(
        db=d.db, embedder=d.embedder, model=d.model, settings=settings, web_service=d.web_service,
        config=GraphConfig(0, cfg.max_llm_retries, cfg.step_timeout_seconds, cfg.max_sessions), user_id=d.user_id, on_event=d.on_event, today=d.today,
    ))
    web_available = d.registry.ctx.web_available

    def say(stage: str) -> None:
        emit(d.on_event, stage)

    # ------------------------------------------------------------------------ 1. planner ---
    def plan(state: AgentState) -> dict:
        say("understanding_question")
        question = state["question"]
        try:
            docs_available = d.db[DOCUMENTS].count_documents({"project_id": ObjectId(state["project_id"]), "status": "READY"}) > 0
        except Exception:  # noqa: BLE001 - the search step reports a database problem properly
            docs_available = True
        out = _structured_call(
            d.model, PLANNER_PROMPT, ResearchPlan,
            {"history": history_to_messages(state.get("conversation_history", [])), "question": question,
             "docs_note": "yes" if docs_available else "no (the project has no ready documents)", "web_note": "yes" if web_available else "no", "today": d.today},
        )
        if out:
            p = out.model_dump()
            wants_docs, wants_web = "documents" in p["preferred_sources"], "web" in p["preferred_sources"]
        else:
            h = heuristic_plan(question, docs_available, web_available)
            p = {"goal": question[:300], "sub_questions": [], "verification_required": bool(h["use_documents"] or h["use_web"]), "time_sensitive": h["time_sensitive"],
                 "needs_clarification": False, "clarification": None, "standalone_question": question}
            wants_docs, wants_web = h["use_documents"], h["use_web"]
        use_docs, use_web = wants_docs and docs_available, wants_web and web_available
        warnings = []
        if wants_web and not web_available:
            warnings.append("Web search isn't configured on this server, so this answer can't use current web information.")
        if wants_docs and not docs_available:
            warnings.append("This project has no ready documents yet, so your uploads weren't searched.")
        if not use_docs and not use_web and (wants_docs or wants_web) and docs_available:
            use_docs = True  # the wanted source is unavailable: the other one is the best remaining evidence
        clarify = bool(p["needs_clarification"]) and not (use_docs or use_web)
        preferred = [n for n, on in (("documents", use_docs), ("web", use_web)) if on]
        route = " and ".join(preferred) or "no"
        return {
            "research_plan": {"goal": p["goal"], "sub_questions": p["sub_questions"], "preferred_sources": preferred, "use_documents": wants_docs, "use_web": wants_web,
                              "needs_clarification": bool(p["needs_clarification"]), "clarification": p["clarification"] if clarify else None},
            "current_goal": p["goal"], "sub_questions": list(p["sub_questions"]), "verification_required": bool(p["verification_required"]) and bool(preferred),
            "search_query": clean_query(p["standalone_question"]) or question, "time_sensitive": bool(p["time_sensitive"]),
            "docs_available": docs_available, "web_available": web_available, "use_documents": use_docs, "use_web": use_web, "warnings": warnings,
            "trace": [step("analyze_question", "completed", summary=_plan_summary(preferred))],
        }

    # --------------------------------------------------------------- 2. decide the next action ---
    def agent(state: AgentState) -> dict:
        n = state.get("iteration_count", 0)
        reason = limit_reached(state, cfg)
        if reason:
            # a limit only matters if the agent still had something to do
            unbounded = replace(cfg, max_iterations=10**6, max_tool_calls=10**6)
            pending = default_action(state, unbounded, settings.max_pages_to_fetch)["action"] != "answer"
            return {"next_action": {"action": "answer", "decided_by": "limit"}, "limit_reason": reason if pending else None}
        allowed = allowed_actions(state, cfg)
        default = default_action(state, cfg, settings.max_pages_to_fetch)
        chosen, decided_by = dict(default), "policy"
        options = [a for a in allowed if a != "answer" or default["action"] == "answer"]
        if d.model is not None and len(options) > 1:
            proposal = _structured_call(
                d.model, ACTION_PROMPT, AgentAction,
                {"question": state["question"], "goal": state.get("current_goal", ""), "sub_questions": "; ".join(state.get("sub_questions", [])) or "none",
                 "done": "\n".join(f"- {t['summary']}" for t in state.get("tool_calls", [])) or "- nothing yet",
                 "quality": state.get("evidence_quality", "unknown"), "missing": (state.get("evaluation") or {}).get("missing") or "n/a",
                 "evidence_summary": digest(state.get("combined_context", []), 120)[:1500], "comparison": _comparison_line(state.get("comparison")),
                 "candidates": "\n".join(f"- {sanitize_untrusted(c['title'], 'web')} | {c['url']}" for c in unfetched(state)[:8]) or "none",
                 "allowed": ", ".join(options), "budget": ", ".join(f"{k}={v}" for k, v in budget(state, cfg).items()), "suggested": default["action"]},
            )
            validated = _validate_action(proposal, options, state, default)
            if validated:
                chosen, decided_by = validated, "model"
        chosen["decided_by"] = decided_by
        return {"next_action": chosen, "iteration_count": n + 1}

    def _validate_action(proposal: AgentAction | None, options: list[str], state: AgentState, default: dict) -> dict | None:
        """Accept the model's choice only if it is allowed and well-formed; anything else falls back to the policy."""
        if proposal is None or proposal.action not in options:
            return None
        tried = set(state.get("search_log", []))
        if proposal.action in ("document_search", "web_search"):
            query = clean_query(proposal.query) or (default.get("query") if default["action"] == proposal.action else None) or state["search_query"]
            source = "documents" if proposal.action == "document_search" else "web"
            if search_key(source, query) in tried:
                return None  # never repeat a search
            return {"action": proposal.action, "query": query, "purpose": default.get("purpose", "insufficient") if default["action"] == proposal.action else
                    ("initial" if not state.get("tool_calls") else "insufficient")}
        if proposal.action == "web_fetch":
            known = {c["url"] for c in unfetched(state)}
            urls = [u for u in dict.fromkeys(proposal.urls) if u in known][: max(1, budget(state, cfg)["web_fetches"])]
            return {"action": "web_fetch", "urls": urls} if urls else None
        return {"action": proposal.action}

    # --------------------------------------------------------------------------- 3. tools ---
    def execute_tool(state: AgentState) -> dict:
        act = state["next_action"]
        name = act["action"]
        say(_STAGE[name])
        tool = ACTION_TO_TOOL[name]
        candidates = {c["url"]: c for c in state.get("web_candidates", [])}
        evidence = state.get("combined_context", [])
        args: dict = {}
        claims: list[dict] = []
        if name in ("document_search", "web_search"):
            args = {"query": act["query"]}
        elif name == "web_fetch":
            args = {"urls": act["urls"]}
        elif name == "verify_claims":
            claims = _extract_claims(state)
            args = {"claims": claims}
        out = d.registry.execute(tool, args, evidence=evidence, candidates=candidates, sub_questions=state.get("sub_questions", []))

        update: dict = {"tool_call_count": state.get("tool_call_count", 0) + 1, "tool_calls": [{"tool": tool, "summary": out.summary}]}
        trace_action = "additional_research" if act.get("purpose") in ("insufficient", "missing") and name in ("document_search", "web_search") else {
            "compare_evidence": "evidence_comparison", "verify_claims": "claim_verification"}.get(name, name)
        status = "completed" if out.ok else "failed"
        summary = out.summary
        if trace_action == "additional_research":
            where = "documents" if name == "document_search" else "the web"
            summary = f"Performed another search of {where} because evidence was {'missing for a sub-question' if act.get('purpose') == 'missing' else 'insufficient'}: {out.summary.lower()}" if out.ok else out.summary
        update["trace"] = [step(trace_action, status, summary=summary)]

        if name == "document_search":
            update |= {"searched_documents": True, "search_log": [search_key("documents", act["query"])]}
            if out.ok:
                update["document_results"] = out.data["evidence"]
            else:
                update["errors"] = [_error("documents", out)]
        elif name == "web_search":
            update |= {"searched_web": True, "web_search_count": state.get("web_search_count", 0) + 1, "search_log": [search_key("web", act["query"])]}
            if out.ok:
                known = {c["url"] for c in state.get("web_candidates", [])}
                fresh = [r for r in out.data["results"] if r["url"] not in known]
                update["web_candidates"] = [*state.get("web_candidates", []), *fresh]
            else:
                update["errors"] = [_error("web", out)]
        elif name == "web_fetch":
            update |= {"web_fetch_count": state.get("web_fetch_count", 0) + len(act["urls"]), "fetched_urls": list(act["urls"])}
            if out.ok:
                update["web_results"] = out.data["evidence"]
                update["warnings"] = out.data.get("warnings", [])
            else:
                update["warnings"] = [out.summary]
        elif name == "compare_evidence":
            update["compared_at"] = len(evidence)
            if out.ok:
                update["comparison"] = out.data
        elif name == "verify_claims":
            update["verified_at"] = len(evidence)
            if out.ok:
                by_status = {"supported": [], "unsupported": [], "conflicting": []}
                for r in out.data["results"]:
                    by_status[r["status"]].append(r)
                update |= {"claims": claims, "verified_claims": by_status["supported"], "unverified_claims": by_status["unsupported"], "conflicting_claims": by_status["conflicting"]}
        return update

    def _error(source: str, out) -> dict:
        e = {"source": source, "message": out.error.message if out.error else out.summary, "kind": out.error.kind if out.error else "upstream"}
        if out.error and out.error.retry_after:
            e["retry_after"] = out.error.retry_after
        if e["kind"] == "invalid":
            e["kind"] = "upstream"
        return e

    def _extract_claims(state: AgentState) -> list[dict]:
        evidence = state.get("combined_context", [])
        got = _structured_call(d.model, CLAIMS_PROMPT, ClaimList, {"question": state["question"], "evidence": evidence_lines(evidence)})
        claims = [c.model_dump() for c in got.claims] if got else []
        try:
            return [ClaimInput.model_validate(c).model_dump() for c in claims] or heuristic_claims(state["question"], evidence)
        except ValidationError:
            return heuristic_claims(state["question"], evidence)

    # ------------------------------------------------------------------- 4. observe + evaluate ---
    def evaluate(state: AgentState) -> dict:
        say("checking_evidence")
        evidence = combine(state)
        n = len(evidence)
        update: dict = {"combined_context": evidence, "evidence_items": [i.model_dump() for i in evidence_items(evidence)]}
        tried = set(state.get("search_log", []))
        q = state["search_query"]
        quality, needs, suggested, missing = "GOOD", "none", None, ""
        has_web = any(e["source_type"] == "web" for e in evidence)
        if not evidence:
            quality, missing = "INSUFFICIENT", "nothing was retrieved yet"
        elif state.get("time_sensitive") and state.get("web_available") and not has_web and (state.get("web_search_count", 0) < cfg.max_web_searches or unfetched(state)):
            quality, needs, missing = "INSUFFICIENT", "web", "current information"
        elif state.get("assessed_count") == n and state.get("last_assessment"):
            quality, needs, suggested, missing = (state["last_assessment"].get(k) for k in ("quality", "needs", "suggested", "missing"))  # same evidence: no new question to the model
        elif d.model is not None:
            a = _structured_call(
                d.model, EVALUATOR_PROMPT, EvidenceAssessment,
                {"question": state["question"], "queries": "; ".join(state.get("search_log", [])) or "none", "today": d.today,
                 "docs_note": "yes" if state.get("docs_available") else "no", "web_note": "yes" if state.get("web_available") else "no", "digest": digest(evidence)},
            )
            if a is not None:
                quality, needs, suggested, missing = a.quality, a.needs, a.suggested_query, a.missing
            update |= {"assessed_count": n, "last_assessment": {"quality": quality, "needs": needs, "suggested": suggested, "missing": missing}}
        conflicts = bool((state.get("comparison") or {}).get("conflicts")) or bool(state.get("conflicting_claims"))
        if quality == "GOOD" and conflicts:
            quality, missing = "CONFLICTING", "sources disagree"
        ev: dict = {}
        if quality == "INSUFFICIENT":
            query = clean_query(suggested) or q
            if state.get("time_sensitive") and needs in ("web", "both", "none") and current_year() not in query:
                query = f"{query} {current_year()}"
            want_docs = state.get("docs_available") and (needs in ("documents", "both") or (needs == "none" and not evidence)) and search_key("documents", query) not in tried
            want_web = state.get("web_available") and (needs in ("web", "both") or (needs == "none" and not evidence)) and search_key("web", query) not in tried
            ev = {"missing": missing, "next_query": query, "next_documents": bool(want_docs), "next_web": bool(want_web)}
        update |= {"evidence_quality": quality, "evaluation": ev}
        marker = f"{quality}:{n}"
        pending_pages = not evidence and bool(unfetched(state))  # search results are waiting to be read: not an evaluation yet
        if state.get("last_evaluation") != marker and not pending_pages:
            text = {"GOOD": "Evidence was sufficient", "INSUFFICIENT": f"Evidence was insufficient ({missing or 'more is needed'})",
                    "CONFLICTING": "Evidence contained conflicting information"}[quality]
            update["trace"] = [step("evidence_evaluation", "completed", detail=quality, summary=text)]
            update["last_evaluation"] = marker
        return update

    # ------------------------------------------------------------------------- 5. finalize ---
    def finalize(state: AgentState) -> dict:
        """Last step before writing: snippet fallback for unread results, then the notes the answer prompt receives."""
        update: dict = {}
        evidence = list(state.get("combined_context", []))
        if not any(e["source_type"] == "web" for e in evidence) and state.get("web_candidates"):
            now = datetime.now(timezone.utc).isoformat()
            snippets = [
                {"source_type": "web", "content": c["snippet"], "title": c["title"], "url": c["url"], "domain": _domain(c["url"]), "published_date": c.get("published_date"),
                 "retrieved_at": now, "content_kind": "snippet", "snippet": c["snippet"][:300]}
                for c in state["web_candidates"][:3] if len(c.get("snippet") or "") >= 40
            ]
            if snippets:
                update["web_results"] = snippets
                evidence = combine({**state, "web_results": snippets})
                update["combined_context"] = evidence
                update["trace"] = [step("web_snippets", "completed", summary=f"Used the search snippets of {_plural(len(snippets), 'result')} because no page was read")]
        notes = [STRUCTURE_NOTE]
        done = [t["summary"] for t in state.get("tool_calls", [])]
        notes.append("Research actually performed: " + ("; ".join(done) if done else "none") + ". Do not claim any other research was done.")
        for label, key, rule in (("Verified claims", "verified_claims", "state these with confidence and cite them"),
                                 ("Conflicting claims", "conflicting_claims", "present these as disputed, never as settled fact, and say what each side reports"),
                                 ("Unverified claims", "unverified_claims", "say the sources do not confirm these, or leave them out")):
            items = state.get(key) or []
            if items:
                notes.append(f"{label} ({rule}): " + " | ".join(c["text"] for c in items[:6]))
        comparison = state.get("comparison") or {}
        for c in comparison.get("conflicts", [])[:3]:
            notes.append("Sources disagree on: " + " VS ".join(c["statements"]))
        if comparison.get("missing"):
            notes.append("No evidence was found for: " + "; ".join(comparison["missing"]))
        reason = state.get("limit_reason")
        if reason:
            notes.append("The research limits were reached before every check was done; say briefly that the research was stopped early if it matters for the answer.")
            if state.get("evidence_quality") != "GOOD":
                update["warnings"] = ["The research limits were reached, so this answer uses the evidence collected so far and may be incomplete."]
            update["trace"] = [*update.get("trace", []), step("research_limit_reached", "completed", summary=f"Stopped research at the {reason.replace('_', ' ')} limit and answered from the evidence collected")]
        update["agent_notes"] = [n[:900] for n in notes]
        update["status"] = "running"
        return update

    def _domain(url: str) -> str:
        from app.services.web.search import domain_of

        return domain_of(url)

    return {
        "plan": plan, "agent": agent, "execute_tool": execute_tool, "evaluate": evaluate, "finalize": finalize,
        "clarify": reused["clarify"], "answer_generator": reused["answer_generator"], "citation_builder": reused["citation_builder"], "final_validator": reused["final_validator"],
    }


def _comparison_line(c: dict | None) -> str:
    if not c:
        return "not done"
    return f"{len(c.get('agreements', []))} agreements, {len(c.get('conflicts', []))} conflicts, {len(c.get('missing', []))} sub-questions without evidence"
