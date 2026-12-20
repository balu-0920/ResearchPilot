from fastapi import APIRouter

from app.api.dependencies import CurrentUser, DbDep, EmbedderDep, LLMDep, SettingsDep
from app.services.guardrails import validate_question
from app.schemas.rag import RagQueryRequest, RagQueryResponse, SourceRef
from app.services.chat import load_history
from app.services.messages.chat import sources_to_dicts
from app.services.projects import get_owned_project
from app.services.rag.pipeline import answer_question
from app.services.sessions import get_owned_session
from app.core.exceptions import NotFoundError

router = APIRouter(tags=["rag"])


@router.post("/projects/{project_id}/rag/query", response_model=RagQueryResponse)
def rag_query(
    project_id: str, data: RagQueryRequest, user: CurrentUser, db: DbDep, embedder: EmbedderDep, llm: LLMDep, settings: SettingsDep
):
    """Question answering over one project's documents. Nothing is stored; if `session_id` is given, that
    session's recent messages are used only to understand follow-up questions."""
    project = get_owned_project(db, user["_id"], project_id)  # ownership check BEFORE retrieval
    question = validate_question(data.question, settings)
    history = []
    if data.session_id:
        session = get_owned_session(db, user["_id"], data.session_id)
        if session["project_id"] != project["_id"]:
            raise NotFoundError("Session not found")
        history = load_history(db, session["_id"], settings.max_history_messages)
    result = answer_question(db, embedder, llm, settings, project["_id"], question, history)

    debug = None
    if data.debug and settings.rag_debug:  # developer diagnostics: off unless RAG_DEBUG=true
        debug = {
            "query": data.question,
            "search_query": result.search_query,
            "retrieved_chunks": [
                {
                    "chunk_id": d.metadata["chunk_id"],
                    "document_id": d.metadata["document_id"],
                    "filename": d.metadata["filename"],
                    "page": d.metadata["page"],
                    "score": round(d.metadata["score"], 4),
                }
                for d in result.documents
            ],
        }
    return RagQueryResponse(
        answer=result.answer,
        sources=[SourceRef(**s) for s in sources_to_dicts(result)],
        answered_from_documents=result.answered_from_documents,
        session_id=data.session_id,
        debug=debug,
    )
