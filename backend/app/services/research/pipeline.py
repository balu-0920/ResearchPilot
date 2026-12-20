"""Research in an explicit mode chosen by the user: documents, web, or both.

documents  -> the Phase 3 document RAG chain, unchanged (services/rag/pipeline.py)
web        -> condense -> WebSearchRetriever -> context -> WEB prompt -> model -> validated citations
both       -> condense -> document retriever + web retriever -> context combiner -> COMBINED prompt -> model

Sources in the result come only from retrieved metadata (MongoDB chunks, search results, fetched pages).
There is no router here: the mode is the user's choice. Each function is a plain, stateless service call that a
later orchestration layer could use as a node.
"""
import logging
import re
from datetime import date

from bson import ObjectId
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import Runnable, RunnableBranch, RunnableLambda, RunnablePassthrough
from pymongo.database import Database

from app.core.config import Settings
from app.core.exceptions import DomainError
from app.services.llm.model import translate_llm_error
from app.services.rag.embeddings import Embedder
from app.services.rag.errors import LLMNotConfiguredError
from app.services.rag.pipeline import RagAnswer, StageCallback, answer_question, build_condense_step, build_generator, emit, resolve_citations
from app.services.rag.retriever import MongoVectorRetriever
from app.services.research.context_combiner import combine_context
from app.services.research.models import ResearchMode, ResearchResult, ResearchSource
from app.services.research.prompts import COMBINED_ANSWER_PROMPT, COMBINED_NO_INFO_ANSWER, WEB_ANSWER_PROMPT, WEB_NO_INFO_ANSWER
from app.services.web.errors import WebSearchError, WebSearchNotConfiguredError
from app.services.web.retriever import WebSearchRetriever
from app.services.web.search import normalize_url
from app.services.web.service import WebResearchService

logger = logging.getLogger("researchpilot.research")

_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")


def scrub_unknown_urls(answer: str, context: str) -> str:
    """Remove URLs from the answer that the model was never given (it must not invent links).

    Real citations are listed by the application from search results; a URL typed by the model is only
    kept if it appears in the context it was shown.
    """
    allowed = {normalize_url(u.rstrip(".,;:!?")) for u in _URL_RE.findall(context)}

    def _check(match: re.Match) -> str:
        raw = match.group(0)
        trimmed = raw.rstrip(".,;:!?")
        return raw if normalize_url(trimmed) in allowed else "(link removed)" + raw[len(trimmed):]

    return _URL_RE.sub(_check, answer)


def uses_web(mode: str) -> bool:
    return mode in ("web", "both")


def _document_result(question_result, mode: ResearchMode) -> ResearchResult:
    sources = [
        ResearchSource(
            index=s.index, type="document", title=s.filename, document_id=s.document_id, chunk_id=s.chunk_id,
            filename=s.filename, page=s.page, score=s.score,
        )
        for s in question_result.sources
    ]
    return ResearchResult(
        answer=question_result.answer, sources=sources, mode=mode, answered_from_sources=question_result.answered_from_documents,
        search_query=question_result.search_query, document_count=len(question_result.documents),
    )


def build_research_chain(
    *,
    model: BaseChatModel | None,
    settings: Settings,
    mode: ResearchMode,
    document_retriever: MongoVectorRetriever | None,
    web_retriever: WebSearchRetriever | None,
    warnings: list[str],
    on_stage: StageCallback | None = None,
    today: str | None = None,
) -> Runnable:
    """The web / both chain. Input {"question", "history"}; output ResearchResult."""
    both = mode == "both"
    condense = build_condense_step(model)
    prompt = COMBINED_ANSWER_PROMPT if both else WEB_ANSWER_PROMPT
    no_info = COMBINED_NO_INFO_ANSWER if both else WEB_NO_INFO_ANSWER
    generate = build_generator(model, prompt)
    today = today or date.today().isoformat()

    def _documents(x: dict) -> list:
        if not both or document_retriever is None:
            return []
        emit(on_stage, "searching_documents")
        return document_retriever.invoke(x["search_query"])

    def _web(x: dict) -> list:
        if web_retriever is None:  # "both" without a configured search provider: documents only
            return []
        emit(on_stage, "searching_web")
        try:
            return web_retriever.invoke(x["search_query"])
        except (WebSearchError, WebSearchNotConfiguredError) as exc:
            if not both:
                raise
            warnings.append(f"{exc.message} This answer uses your documents only.")
            return []

    def _combine(x: dict) -> dict:
        if both:
            emit(on_stage, "combining")
        text, sources = combine_context(x["document_docs"], x["web_docs"], settings.max_context_chars)
        return {**x, "context": text, "sources": sources}

    def _no_info(x: dict) -> ResearchResult:
        return ResearchResult(no_info, [], mode, False, x["search_query"], list(warnings), len(x["document_docs"]), len(x["web_docs"]))

    def _answer(x: dict) -> ResearchResult:
        emit(on_stage, "generating")
        out: RagAnswer = generate.invoke(
            {"question": x["question"], "history": x["history"], "context": x["context"], "today": today}
        )
        answer = out.answer.strip()
        if not answer:
            raise OutputParserException("empty answer")
        text, cited = resolve_citations(answer, x["sources"], out.source_ids)
        text = scrub_unknown_urls(text or answer, x["context"])
        return ResearchResult(text, cited, mode, True, x["search_query"], list(warnings), len(x["document_docs"]), len(x["web_docs"]))

    return (
        RunnablePassthrough.assign(search_query=condense)
        | RunnablePassthrough.assign(document_docs=RunnableLambda(_documents))
        | RunnablePassthrough.assign(web_docs=RunnableLambda(_web))
        | RunnableLambda(_combine)
        | RunnableBranch((lambda x: not x["sources"], RunnableLambda(_no_info)), RunnableLambda(_answer))
    )


def answer_research(
    db: Database,
    embedder: Embedder,
    model: BaseChatModel | None,
    settings: Settings,
    web_service: WebResearchService | None,
    project_id: ObjectId | None,
    question: str,
    mode: ResearchMode,
    history: list[BaseMessage] | None = None,
    on_stage: StageCallback | None = None,
) -> ResearchResult:
    """Answer in the given mode. `project_id` (ownership already verified by the caller) is required for
    documents/both. Raises DomainError subclasses with user-safe messages."""
    history = history or []
    web_ready = web_service is not None and web_service.configured

    if mode == "documents":
        if project_id is None:
            raise ValueError("documents mode needs a project")
        return _document_result(answer_question(db, embedder, model, settings, project_id, question, history, on_stage), mode)

    # Fail fast, before spending a search call or a model call.
    if model is None:
        raise LLMNotConfiguredError("The AI assistant isn't configured on this server yet.")
    if mode == "web" and not web_ready:
        raise WebSearchNotConfiguredError("Web search isn't configured on this server yet.")

    warnings: list[str] = []
    if mode == "both" and not web_ready:
        warnings.append("Web search isn't configured on this server, so this answer uses your documents only.")
    document_retriever = (
        MongoVectorRetriever(db=db, embedder=embedder, settings=settings, project_id=project_id) if mode == "both" else None
    )
    web_retriever = WebSearchRetriever(service=web_service, on_stage=on_stage) if web_ready else None
    chain = build_research_chain(
        model=model, settings=settings, mode=mode, document_retriever=document_retriever,
        web_retriever=web_retriever, warnings=warnings, on_stage=on_stage,
    )
    try:
        result: ResearchResult = chain.invoke({"question": question, "history": history})
    except DomainError:
        raise
    except Exception as exc:
        raise translate_llm_error(exc) from exc
    if web_retriever is not None:
        result.warnings.extend(w for w in web_retriever.warnings if w not in result.warnings)
    return result
