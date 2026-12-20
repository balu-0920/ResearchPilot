"""Runs the agentic research graph for one question and records the run.

Same contract as the Phase 5 `run_research_graph`: the route has authenticated the user; here the SESSION is verified as
theirs, the project id comes from that session (never from the question or the model), the tools are bound to that
project, history is read from this session only, and a `research_runs` record (status, timestamps, counters, source
metadata, errors, high-level trace) is written. No reasoning is stored.
"""
import logging

from bson import ObjectId
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.errors import GraphRecursionError
from pymongo.database import Database

from app.core.config import Settings
from app.core import telemetry
from app.core.exceptions import DomainError, ServiceUnavailableError, UpstreamError
from app.db.mongo import RESEARCH_RUNS
from app.services.agents.config import AgentConfig
from app.services.analytics.run_metrics import begin, finish_fields
from app.services.agents.graph import build_agent_graph
from app.services.agents.nodes import AgentDeps
from app.services.agents.tools import ToolContext, ToolRegistry
from app.services.agents.trace import numbered_trace
from app.services.chat.history import load_history
from app.services.graph.service import GraphRuntime, _failure_error, _now, _record, _source_metadata, initial_state, run_research_graph
from app.services.graph.utils import history_to_dicts
from app.services.projects import get_owned_project
from app.services.rag.embeddings import Embedder
from app.services.rag.errors import LLMNotConfiguredError
from app.services.rag.pipeline import StageCallback
from app.services.research.models import ResearchResult, ResearchSource
from app.services.web.service import WebResearchService

logger = logging.getLogger("researchpilot.agent")


def agent_initial_state(question: str, project_id: str, session_id: str, history: list[dict]) -> dict:
    """A COMPLETE fresh state (every key set), so nothing can be inherited from an earlier run on the same session."""
    return {
        **initial_state(question, project_id, session_id, history),
        "current_goal": "", "sub_questions": [], "verification_required": False, "next_action": {}, "tool_calls": [], "web_candidates": [],
        "fetched_urls": [], "iteration_count": 0, "tool_call_count": 0, "web_search_count": 0, "web_fetch_count": 0, "evidence_items": [],
        "comparison": {}, "compared_at": -1, "assessed_count": -1, "last_assessment": {}, "last_evaluation": "", "claims": [], "verified_claims": [],
        "unverified_claims": [], "conflicting_claims": [], "verified_at": -1, "agent_notes": [], "limit_reason": None,
    }


def run_agent_research(
    db: Database,
    embedder: Embedder,
    model: BaseChatModel | None,
    settings: Settings,
    web_service: WebResearchService | None,
    runtime: GraphRuntime,
    user_id: ObjectId,
    session: dict,
    question: str,
    history: list | None = None,
    on_stage: StageCallback | None = None,
) -> ResearchResult:
    """`session` must come from get_owned_session(): its project_id is the only project the agent's tools may touch."""
    if model is None:
        raise LLMNotConfiguredError("The AI assistant isn't configured on this server yet.")
    cfg = AgentConfig.from_settings(settings)
    project_id, session_id = str(session["project_id"]), str(session["_id"])
    get_owned_project(db, user_id, project_id)  # the tools are bound to a project this user owns, or the run doesn't start
    if history is None:
        history = load_history(db, session["_id"], settings.max_history_messages)

    started = _now()
    tele, before = begin()
    run_id = None
    try:
        run_id = db[RESEARCH_RUNS].insert_one({
            "project_id": session["project_id"], "session_id": session["_id"], "question": question, "status": "running", "agent_mode": "agentic",
            "started_at": started, "completed_at": None, "sources_count": 0, "created_at": started,
        }).inserted_id
    except Exception:  # noqa: BLE001
        logger.warning("Could not record research run start")

    ctx = ToolContext(db=db, embedder=embedder, settings=settings, web_service=web_service, project_id=session["project_id"], user_id=user_id,
                      config=cfg, limiter=runtime.limiter, on_stage=on_stage)
    deps = AgentDeps(db=db, embedder=embedder, model=model, settings=settings, web_service=web_service, config=cfg, user_id=user_id,
                     project_id=session["project_id"], registry=ToolRegistry(ctx), on_event=on_stage, today=started.date().isoformat())
    graph = build_agent_graph(deps, runtime.checkpoints.saver)
    config = {**runtime.checkpoints.begin(session_id), "recursion_limit": cfg.recursion_limit, "callbacks": [telemetry.LLMCallCounter(tele)]}
    state = agent_initial_state(question, project_id, session_id, history_to_dicts(history))

    def fail(exc: DomainError, final: dict | None = None) -> DomainError:
        final = final or {}
        counters = _counters(final)
        _record(db, run_id, {"error": exc.message, "errors": final.get("errors", []), "trace": numbered_trace(final.get("trace", [])), **counters,
                             **finish_fields(started, tele, before, status="failed", sources=[], iterations=counters["iterations"],
                                             tool_calls=counters["tool_calls_count"], error_kind=type(exc).__name__)})
        return exc

    try:
        final = graph.invoke(state, config)
    except DomainError as exc:
        raise fail(exc) from exc
    except GraphRecursionError as exc:
        logger.error("Research agent hit its step limit for session %s", session_id)
        raise fail(UpstreamError("The research took too many steps and was stopped. Please try a more specific question.")) from exc
    except TimeoutError as exc:
        raise fail(UpstreamError("The research took too long and was stopped. Please try again.")) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Research agent failed for session %s", session_id)
        raise fail(ServiceUnavailableError("The research agent failed. Please try again.")) from exc

    if final.get("failure"):
        raise fail(_failure_error(final["failure"]), final)

    trace = numbered_trace(final.get("trace", []))
    sources = final.get("sources", [])
    evidence = final.get("combined_context", [])
    counters = _counters(final)
    result = ResearchResult(
        answer=final.get("answer") or "", sources=[ResearchSource(**s) for s in sources], mode="auto",
        answered_from_sources=bool(final.get("candidate_sources")), search_query=final.get("search_query", ""),
        warnings=[*final.get("warnings", []), *[e["message"] for e in final.get("errors", [])]],
        document_count=sum(1 for e in evidence if e["source_type"] == "document"), web_count=sum(1 for e in evidence if e["source_type"] == "web"),
        trace=trace, run_id=str(run_id) if run_id else None,
        metadata={"iterations": counters["iterations"], "tool_calls": counters["tool_calls_count"], "sources_used": len(sources)},
    )
    metrics = finish_fields(started, tele, before, status="completed", sources=sources, iterations=counters["iterations"], tool_calls=counters["tool_calls_count"])
    result.metadata["duration_ms"] = metrics["duration_ms"]
    result.metadata["llm_calls"] = metrics["llm_calls"]
    _record(db, run_id, {"sources": _source_metadata(sources), "answer": result.answer, "errors": final.get("errors", []), "trace": trace,
                         **counters, **metrics})
    return result


def _counters(final: dict) -> dict:
    return {
        "iterations": final.get("iteration_count", 0), "tool_calls_count": final.get("tool_call_count", 0),
        "verified_claims_count": len(final.get("verified_claims", [])), "unverified_claims_count": len(final.get("unverified_claims", [])),
        "conflicting_claims_count": len(final.get("conflicting_claims", [])),
        "tools_used": [t["tool"] for t in final.get("tool_calls", []) if isinstance(t, dict) and t.get("tool")],  # names only, for evaluation
    }


def run_auto_research(db, embedder, model, settings, web_service, runtime, user_id, session, question, history=None, on_stage=None) -> ResearchResult:
    """The `auto` mode entry point: the agent by default, the Phase 5 fixed workflow when RESEARCH_ENGINE=workflow."""
    run = run_research_graph if settings.research_engine == "workflow" else run_agent_research
    return run(db, embedder, model, settings, web_service, runtime, user_id, session, question, history, on_stage)
