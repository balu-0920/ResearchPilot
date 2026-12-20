"""Entry points the routes call: rate limiting, session ownership, history, then the research pipeline."""
from bson import ObjectId
from langchain_core.language_models.chat_models import BaseChatModel
from pymongo.database import Database

from app.core.config import Settings
from app.services.chat import load_history
from app.services.rag.embeddings import Embedder
from app.services.rag.pipeline import StageCallback
from app.services.agents.service import run_auto_research
from app.services.graph.service import GraphRuntime
from app.services.research.models import ResearchMode, ResearchResult
from app.services.research.pipeline import answer_research, uses_web
from app.services.sessions import get_owned_session
from app.services.web.rate_limit import RateLimiter
from app.services.web.service import WebResearchService


def enforce_web_rate_limit(limiter: RateLimiter, user_id: ObjectId, mode: str) -> None:
    """Only requests that will call the external search API count."""
    if uses_web(mode):
        limiter.check(str(user_id))


def research_in_session(
    db: Database,
    embedder: Embedder,
    llm: BaseChatModel | None,
    settings: Settings,
    web_service: WebResearchService | None,
    user_id: ObjectId,
    session_id: str,
    question: str,
    mode: ResearchMode,
    on_stage: StageCallback | None = None,
    runtime: GraphRuntime | None = None,
) -> ResearchResult:
    """Research for a session: ownership is verified first, history comes from this session only. Nothing is stored."""
    session = get_owned_session(db, user_id, session_id)
    history = load_history(db, session["_id"], settings.max_history_messages)
    if mode == "auto":  # LangGraph decides which sources to use
        return run_auto_research(db, embedder, llm, settings, web_service, _runtime(runtime), user_id, session, question, history, on_stage)
    return answer_research(db, embedder, llm, settings, web_service, session["project_id"], question, mode, history, on_stage)


def _runtime(runtime: GraphRuntime | None) -> GraphRuntime:
    if runtime is None:
        raise RuntimeError("Automatic research needs a GraphRuntime")
    return runtime
