from fastapi import APIRouter

from app.api.dependencies import CurrentUser, DbDep, EmbedderDep, LLMDep, SettingsDep, GraphRuntimeDep, WebLimiterDep, WebServiceDep, rate_limited
from app.services.guardrails import validate_question
from app.schemas.common import ErrorResponse
from app.schemas.rag import SourceRef
from app.schemas.research import (
    ResearchQueryRequest,
    ResearchQueryResponse,
    WebQueryRequest,
    WebSearchRequest,
    WebSearchResponse,
    WebSearchResultOut,
)
from app.services.research.models import ResearchResult
from app.services.research.pipeline import answer_research
from app.services.research.service import enforce_web_rate_limit, research_in_session
from app.services.web.errors import WebSearchNotConfiguredError

router = APIRouter(prefix="/research", tags=["research"])
ERRORS = {
    401: {"model": ErrorResponse, "description": "Missing or invalid access token"},
    404: {"model": ErrorResponse, "description": "Session not found (or not yours)"},
    422: {"model": ErrorResponse, "description": "Invalid input (for example a question that is too long)"},
    429: {"model": ErrorResponse, "description": "Rate limit exceeded; see the Retry-After header"},
    502: {"model": ErrorResponse, "description": "The AI or search service failed"},
    503: {"model": ErrorResponse, "description": "A required service is not configured or unavailable"},
}


def _response(result: ResearchResult, session_id: str | None) -> ResearchQueryResponse:
    return ResearchQueryResponse(
        answer=result.answer,
        sources=[SourceRef(**s.to_dict()) for s in result.sources],
        mode=result.mode,
        answered_from_sources=result.answered_from_sources,
        session_id=session_id,
        warnings=result.warnings,
        research_trace=result.trace,
        metadata=result.metadata,
    )


@router.post("/web-search", response_model=WebSearchResponse, dependencies=[rate_limited("research")], responses=ERRORS)
def web_search(data: WebSearchRequest, user: CurrentUser, web: WebServiceDep, limiter: WebLimiterDep):
    """Search the web and return normalised results (no pages are fetched, no model is called)."""
    if web is None or not web.configured:
        raise WebSearchNotConfiguredError("Web search isn't configured on this server yet.")
    enforce_web_rate_limit(limiter, user["_id"], "web")
    results = web.search(data.query, data.max_results)
    return WebSearchResponse(query=data.query, results=[WebSearchResultOut(**r.public()) for r in results])


@router.post("/web-query", response_model=ResearchQueryResponse, dependencies=[rate_limited("research")], responses=ERRORS)
def web_query(
    data: WebQueryRequest, user: CurrentUser, db: DbDep, embedder: EmbedderDep, llm: LLMDep, settings: SettingsDep,
    web: WebServiceDep, limiter: WebLimiterDep,
):
    """Answer from the web only. With `session_id`, that session's recent messages resolve follow-ups. Nothing is stored."""
    question = validate_question(data.question, settings)
    enforce_web_rate_limit(limiter, user["_id"], "web")
    if data.session_id:
        result = research_in_session(db, embedder, llm, settings, web, user["_id"], data.session_id, question, "web")
    else:
        result = answer_research(db, embedder, llm, settings, web, None, question, "web")
    return _response(result, data.session_id)


@router.post("/query", response_model=ResearchQueryResponse, dependencies=[rate_limited("research")], responses=ERRORS)
def research_query(
    data: ResearchQueryRequest, user: CurrentUser, db: DbDep, embedder: EmbedderDep, llm: LLMDep, settings: SettingsDep,
    web: WebServiceDep, limiter: WebLimiterDep, runtime: GraphRuntimeDep,
):
    """Research a question. By default (mode `auto`) LangGraph decides whether to use documents, the web or both.

    Explicit `documents` / `web` / `both` still run the fixed Phase 4 pipeline. The session fixes the project
    (ownership is checked first); the response carries a high-level `research_trace`, never internal reasoning.
    """
    question = validate_question(data.question, settings)
    enforce_web_rate_limit(limiter, user["_id"], data.mode)
    result = research_in_session(db, embedder, llm, settings, web, user["_id"], data.session_id, question, data.mode, runtime=runtime)
    return _response(result, data.session_id)
