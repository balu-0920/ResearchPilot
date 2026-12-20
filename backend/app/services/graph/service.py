"""Runs the research graph for one question and records the run.

The route has already authenticated the user. Here the SESSION is verified as theirs, the project id comes from that
session (never from the question or the model), history is read from that session only, the graph runs, and a
`research_runs` record (status, timestamps, source metadata, errors, high-level trace) is written. No reasoning is stored.
"""
import logging
from datetime import datetime, timezone

from bson import ObjectId
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.errors import GraphRecursionError
from pymongo.database import Database

from app.core.config import Settings
from app.core import telemetry
from app.core.exceptions import DomainError, RateLimitedError, ServiceUnavailableError, UpstreamError
from app.db.mongo import RESEARCH_RUNS
from app.services.analytics.run_metrics import begin, finish_fields
from app.services.chat.history import load_history
from app.services.graph.checkpoint import ResearchCheckpoints
from app.services.graph.config import GraphConfig
from app.services.graph.graph import build_research_graph
from app.services.graph.nodes import GraphDeps
from app.services.graph.state import ResearchState
from app.services.graph.utils import history_to_dicts
from app.services.rag.embeddings import Embedder
from app.services.rag.errors import LLMNotConfiguredError
from app.services.rag.pipeline import StageCallback
from app.services.research.models import ResearchResult, ResearchSource
from app.services.web.rate_limit import RateLimiter
from app.services.web.service import WebResearchService

logger = logging.getLogger("researchpilot.graph")


class GraphRuntime:
    """Process-wide pieces shared by all runs: the checkpoint store and the web rate limiter."""

    def __init__(self, checkpoints: ResearchCheckpoints, limiter: RateLimiter | None = None):
        self.checkpoints = checkpoints
        self.limiter = limiter


def initial_state(question: str, project_id: str, session_id: str, history: list[dict]) -> ResearchState:
    """A COMPLETE fresh state: every key is set, so nothing can be inherited from an earlier run."""
    return {
        "question": question, "project_id": project_id, "session_id": session_id, "conversation_history": history,
        "research_plan": {}, "search_query": question, "use_documents": False, "use_web": False, "time_sensitive": False,
        "docs_available": False, "web_available": False, "searched_documents": False, "searched_web": False, "search_log": [],
        "document_results": [], "web_results": [], "combined_context": [], "evidence_quality": "unknown", "evaluation": {},
        "retry_count": 0, "limit_reached": False, "llm_attempts": 0, "context_text": "", "candidate_sources": [], "raw_answer": {},
        "validation_errors": [], "retry_generation": False, "answer": None, "sources": [], "errors": [], "warnings": [],
        "trace": [], "status": "running", "failure": None,
    }


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _failure_error(failure: dict) -> DomainError:
    kind, message = failure.get("kind"), failure.get("message") or "The research failed. Please try again."
    if kind == "rate_limited":
        return RateLimitedError(message, int(failure.get("retry_after") or 60))
    if kind == "unavailable":
        return ServiceUnavailableError(message)
    return UpstreamError(message)


def _record(db: Database, run_id: ObjectId | None, fields: dict) -> None:
    if run_id is None:
        return
    try:
        db[RESEARCH_RUNS].update_one({"_id": run_id}, {"$set": fields})
    except Exception:  # noqa: BLE001 - bookkeeping must never break the answer
        logger.warning("Could not update research run %s", run_id)


def _source_metadata(sources: list[dict]) -> list[dict]:
    keep = ("index", "type", "title", "document_id", "chunk_id", "filename", "page", "url", "domain")
    return [{k: s[k] for k in keep if k in s} for s in sources]


def run_research_graph(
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
    """`session` must come from get_owned_session(): its project_id is the only project the graph may touch."""
    if model is None:
        raise LLMNotConfiguredError("The AI assistant isn't configured on this server yet.")
    cfg = GraphConfig.from_settings(settings)
    project_id, session_id = str(session["project_id"]), str(session["_id"])
    if history is None:
        history = load_history(db, session["_id"], settings.max_history_messages)

    run_id = None
    started = _now()
    tele, before = begin()
    try:
        run_id = db[RESEARCH_RUNS].insert_one({
            "project_id": session["project_id"], "session_id": session["_id"], "question": question, "status": "running",
            "started_at": started, "completed_at": None, "sources_count": 0, "created_at": started, "agent_mode": "workflow",
        }).inserted_id
    except Exception:  # noqa: BLE001
        logger.warning("Could not record research run start")

    deps = GraphDeps(db=db, embedder=embedder, model=model, settings=settings, web_service=web_service, config=cfg,
                     user_id=user_id, limiter=runtime.limiter, on_event=on_stage, today=started.date().isoformat())
    graph = build_research_graph(deps, runtime.checkpoints.saver)
    config = {**runtime.checkpoints.begin(session_id), "recursion_limit": cfg.recursion_limit, "callbacks": [telemetry.LLMCallCounter(tele)]}
    state = initial_state(question, project_id, session_id, history_to_dicts(history))

    def fail(exc: DomainError, trace: list[dict] | None = None, errors: list[dict] | None = None) -> DomainError:
        _record(db, run_id, {"error": exc.message, "errors": errors or [], "trace": trace or [],
                             **finish_fields(started, tele, before, status="failed", sources=[], iterations=0, tool_calls=0, error_kind=type(exc).__name__)})
        return exc

    try:
        final = graph.invoke(state, config)
    except DomainError as exc:
        raise fail(exc) from exc
    except GraphRecursionError as exc:
        logger.error("Research graph hit its step limit for session %s", session_id)
        raise fail(UpstreamError("The research took too many steps and was stopped. Please try a more specific question.")) from exc
    except TimeoutError as exc:
        raise fail(UpstreamError("The research took too long and was stopped. Please try again.")) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Research graph failed for session %s", session_id)
        raise fail(ServiceUnavailableError("The research workflow failed. Please try again.")) from exc

    trace = [{"step": t["step"], "status": t["status"], **({"detail": t["detail"]} if t.get("detail") else {})} for t in final.get("trace", [])]
    if final.get("failure"):
        raise fail(_failure_error(final["failure"]), trace, final.get("errors", []))

    sources = final.get("sources", [])
    evidence = final.get("combined_context", [])
    result = ResearchResult(
        answer=final.get("answer") or "", sources=[ResearchSource(**s) for s in sources], mode="auto",
        answered_from_sources=bool(final.get("candidate_sources")), search_query=final.get("search_query", ""),
        warnings=[*final.get("warnings", []), *[e["message"] for e in final.get("errors", [])]],
        document_count=sum(1 for e in evidence if e["source_type"] == "document"),
        web_count=sum(1 for e in evidence if e["source_type"] == "web"),
        trace=trace, run_id=str(run_id) if run_id else None,
        metadata={"iterations": 1 + final.get("retry_count", 0), "tool_calls": sum(1 for t in trace if t["step"] in ("document_retrieval", "web_research")), "sources_used": len(sources)},
    )
    metrics = finish_fields(started, tele, before, status="completed", sources=sources, iterations=result.metadata["iterations"], tool_calls=result.metadata["tool_calls"])
    result.metadata["duration_ms"] = metrics["duration_ms"]
    result.metadata["llm_calls"] = metrics["llm_calls"]
    _record(db, run_id, {"sources": _source_metadata(sources), "answer": result.answer, "errors": final.get("errors", []), "trace": trace, **metrics})
    return result
