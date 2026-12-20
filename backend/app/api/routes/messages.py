import contextvars
import json
import logging
import queue
import threading

from fastapi import APIRouter, status
from fastapi.responses import StreamingResponse

from app.api.dependencies import CurrentUser, DbDep, EmbedderDep, LLMDep, SettingsDep, GraphRuntimeDep, WebLimiterDep, WebServiceDep, rate_limited
from app.schemas.common import ErrorResponse
from app.services.guardrails import validate_question
from app.schemas.messages import ChatExchangeResponse, MessageCreate, MessageResponse
from app.services import messages as message_service
from app.services.research.service import enforce_web_rate_limit
from app.services.sessions import get_owned_session

logger = logging.getLogger("researchpilot.messages")
router = APIRouter(prefix="/sessions", tags=["messages"])
ERRORS = {
    401: {"model": ErrorResponse, "description": "Missing or invalid access token"},
    404: {"model": ErrorResponse, "description": "Session not found (or not yours)"},
    422: {"model": ErrorResponse, "description": "Invalid input"},
    429: {"model": ErrorResponse, "description": "Rate limit exceeded; see the Retry-After header"},
}


def _to_response(exchange) -> ChatExchangeResponse:
    return ChatExchangeResponse(
        user_message=message_service.serialize_message(exchange.user_message),
        assistant_message=message_service.serialize_message(exchange.assistant_message) if exchange.assistant_message else None,
        warnings=exchange.warnings,
        research_trace=exchange.research_trace,
        error=exchange.error,
    )


@router.get("/{session_id}/messages", response_model=list[MessageResponse])
def list_messages(session_id: str, user: CurrentUser, db: DbDep):
    return [message_service.serialize_message(m) for m in message_service.list_messages(db, user["_id"], session_id)]


@router.post("/{session_id}/messages", response_model=ChatExchangeResponse, status_code=status.HTTP_201_CREATED, dependencies=[rate_limited("research")], responses=ERRORS)
def create_message(
    session_id: str, data: MessageCreate, user: CurrentUser, db: DbDep, embedder: EmbedderDep, llm: LLMDep,
    settings: SettingsDep, web: WebServiceDep, limiter: WebLimiterDep, runtime: GraphRuntimeDep,
):
    """Store the question, answer it in the chosen mode (documents by default, web, or both), store the answer.

    The question is saved even if answering fails; `error` then explains why there is no answer.
    """
    get_owned_session(db, user["_id"], session_id)  # 404 before the web-search limiter counts anything
    content = validate_question(data.content, settings)
    enforce_web_rate_limit(limiter, user["_id"], data.mode)
    exchange = message_service.send_chat_message(
        db, embedder, llm, settings, user["_id"], session_id, content, data.mode, web,
        runtime=runtime,
    )
    return _to_response(exchange)


@router.post("/{session_id}/messages/stream", dependencies=[rate_limited("research")], responses=ERRORS)
def create_message_stream(
    session_id: str, data: MessageCreate, user: CurrentUser, db: DbDep, embedder: EmbedderDep, llm: LLMDep,
    settings: SettingsDep, web: WebServiceDep, limiter: WebLimiterDep, runtime: GraphRuntimeDep,
):
    """Same as POST /messages, but streams progress as newline-delimited JSON so the UI can show real stages:

        {"type": "stage", "stage": "searching_web"}      (also understanding_question, searching_documents, reading_sources, combining,
        checking_evidence, generating, verifying: only the ones that really run)
        {"type": "result", "exchange": {...ChatExchangeResponse...}}      (always the last line)

    Ownership and rate limits are checked BEFORE streaming starts, so those failures are normal HTTP errors.
    """
    get_owned_session(db, user["_id"], session_id)
    content = validate_question(data.content, settings)
    enforce_web_rate_limit(limiter, user["_id"], data.mode)
    events: queue.Queue = queue.Queue()
    log_context = contextvars.copy_context()  # the worker thread keeps the request id for its log lines

    def work() -> None:
        try:
            exchange = message_service.send_chat_message(
                db, embedder, llm, settings, user["_id"], session_id, content, data.mode, web, runtime=runtime,
                on_stage=lambda stage: events.put({"type": "stage", "stage": stage}),
            )
            events.put({"type": "result", "exchange": _to_response(exchange).model_dump(mode="json")})
        except Exception:
            logger.exception("Streaming chat failed in session %s", session_id)
            events.put({"type": "error", "detail": "Something went wrong while generating the answer. Please try again."})
        finally:
            events.put(None)

    threading.Thread(target=log_context.run, args=(work,), daemon=True).start()

    def lines():
        while (event := events.get()) is not None:
            yield json.dumps(event) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
