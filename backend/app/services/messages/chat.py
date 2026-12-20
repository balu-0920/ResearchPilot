"""Chat flow: store the question, run RAG for the session's project, store the answer."""
import logging
import time
from dataclasses import dataclass, field

from bson import ObjectId
from langchain_core.language_models.chat_models import BaseChatModel
from pymongo.database import Database

from app.core.config import Settings
from app.core.exceptions import DomainError
from app.services.messages.service import add_message
from app.services.rag.embeddings import Embedder
from app.services.chat import load_history
from app.services.rag.pipeline import StageCallback
from app.services.research.models import ResearchMode, ResearchResult
from app.services.agents.service import run_auto_research
from app.services.graph.service import GraphRuntime
from app.services.research.pipeline import answer_research
from app.services.web.service import WebResearchService
from app.services.sessions import get_owned_session

logger = logging.getLogger("researchpilot.chat")


@dataclass
class ChatExchange:
    user_message: dict
    assistant_message: dict | None
    error: str | None
    warnings: list[str] = field(default_factory=list)
    research_trace: list[dict] = field(default_factory=list)


def sources_to_dicts(result) -> list[dict]:
    """Document-only RagResult (Phase 3 /rag/query) or ResearchResult -> the citation dicts clients receive."""
    if isinstance(result, ResearchResult):
        return [s.to_dict() for s in result.sources]
    return [
        {
            "index": s.index,
            "type": "document",
            "title": s.filename,
            "document_id": s.document_id,
            "chunk_id": s.chunk_id,
            "filename": s.filename,
            "page": s.page,
            "score": round(s.score, 4),
        }
        for s in result.sources
    ]


def send_chat_message(
    db: Database,
    embedder: Embedder,
    llm: BaseChatModel | None,
    settings: Settings,
    user_id: ObjectId,
    session_id: str,
    content: str,
    mode: ResearchMode = "documents",
    web_service: WebResearchService | None = None,
    on_stage: StageCallback | None = None,
    runtime: GraphRuntime | None = None,
) -> ChatExchange:
    # Ownership of session -> project is verified before anything is stored or retrieved.
    session = get_owned_session(db, user_id, session_id)
    # History is loaded first so the new question isn't part of it; it is scoped to this session only.
    history = load_history(db, session["_id"], settings.max_history_messages)
    user_message = add_message(db, user_id, session_id, content, role="user")
    t0 = time.perf_counter()
    try:
        if mode == "auto":
            if runtime is None:
                raise RuntimeError("Automatic research needs a GraphRuntime")
            result = run_auto_research(db, embedder, llm, settings, web_service, runtime, user_id, session, content, history, on_stage)
        else:
            result = answer_research(db, embedder, llm, settings, web_service, session["project_id"], content, mode, history, on_stage)
    except DomainError as exc:  # embedding / vector search / LLM problems carry user-safe messages
        return ChatExchange(user_message, None, exc.message)
    except Exception:
        logger.exception("Unexpected failure while answering in session %s", session_id)
        return ChatExchange(user_message, None, "Something went wrong while generating the answer. Please try again.")
    trace = getattr(result, "trace", None) or []
    stats = {  # what the "Research Activity" footer shows: counts and time only
        "sources_used": len(result.sources), "steps": len(trace),
        "duration_ms": (getattr(result, "metadata", None) or {}).get("duration_ms") or int((time.perf_counter() - t0) * 1000),
    }
    assistant = add_message(db, user_id, session_id, result.answer, role="assistant", sources=sources_to_dicts(result),
                            research_trace=trace or None, research_stats=stats)
    return ChatExchange(user_message, assistant, None, result.warnings, trace)
