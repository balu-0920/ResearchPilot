"""The RAG chain, composed with LangChain Runnables (LCEL).

    {question, history}
      -> condense_question   (only if there is history: "How is it different...?" -> standalone query)
      -> retriever           (MongoVectorRetriever: Atlas Vector Search filtered by project_id)
      -> format_context      (numbered sources; the app keeps number -> real metadata)
      -> no documents?  -> fixed "couldn't find enough information" answer (the LLM is NOT called)
         otherwise      -> ANSWER_PROMPT | chat model (structured {answer, source_ids})
      -> resolve_citations   (validate the model's source numbers against what was really retrieved)
      -> RagResult

Sources in the result come only from retrieved MongoDB metadata, never from model output.
"""
import logging
import re
from dataclasses import dataclass, field
from typing import Callable

from bson import ObjectId
from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableBranch, RunnableLambda, RunnablePassthrough
from pydantic import BaseModel, Field
from pymongo.database import Database

from app.core.config import Settings
from app.core.exceptions import DomainError
from app.services.llm.model import structured_runnable, translate_llm_error
from app.services.rag.context import SourceInfo, format_context
from app.services.rag.embeddings import Embedder
from app.services.rag.errors import LLMNotConfiguredError
from app.services.rag.prompts import ANSWER_PROMPT, CONDENSE_PROMPT, NO_INFO_ANSWER
from app.services.rag.retriever import MongoVectorRetriever

logger = logging.getLogger("researchpilot.rag")

_CITATION_GROUP_RE = re.compile(r"(\s*)\[(?:Source\s*)?(\d+(?:\s*,\s*(?:Source\s*)?\d+)*)\]")
_NUMBER_RE = re.compile(r"\d+")


class RagAnswer(BaseModel):
    """What the model is asked to return."""

    answer: str = Field(description="The answer, with bracketed citations such as [1] after supported statements.")
    source_ids: list[int] = Field(
        default_factory=list, description="Numbers of the context sources (Source 1, Source 2, ...) used."
    )


@dataclass
class RagResult:
    answer: str
    sources: list[SourceInfo]
    documents: list[Document] = field(default_factory=list)  # everything retrieved (for debug output)
    answered_from_documents: bool = True
    search_query: str = ""


def resolve_citations(
    answer: str, sources: list, source_ids: list[int] | tuple[int, ...] = ()
) -> tuple[str, list]:
    """Validate the model's citations against what was really retrieved. Returns (answer_text, sources).

    * `[n]`, `[n, m]` and `[Source n]` markers that point at a retrieved source are normalised to `[n]`;
      markers that don't match any retrieved source are removed from the text (the model can't create a citation).
    * the returned sources are the valid ones the model cited (in the text or in `source_ids`), taken from
      retrieved metadata. An answer that cites nothing valid shows no sources.
    """
    by_index = {s.index: s for s in sources}
    cited: set[int] = {i for i in source_ids if i in by_index}

    def _fix(match: re.Match) -> str:
        nums = [int(n) for n in _NUMBER_RE.findall(match.group(2))]
        valid = [n for n in dict.fromkeys(nums) if n in by_index]
        cited.update(valid)
        return match.group(1) + "".join(f"[{n}]" for n in valid) if valid else ""

    text = _CITATION_GROUP_RE.sub(_fix, answer)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text).strip()
    return text, [by_index[i] for i in sorted(cited)]


StageCallback = Callable[[str], None]


def emit(on_stage: StageCallback | None, stage: str) -> None:
    """Report progress ("searching_documents", "generating", ...). Never lets a UI callback break the pipeline."""
    if on_stage is not None:
        try:
            on_stage(stage)
        except Exception:  # noqa: BLE001
            logger.debug("stage callback failed", exc_info=True)


def build_condense_step(model: BaseChatModel | None) -> Runnable:
    """{question, history} -> standalone search query. Only calls the model when there is history."""
    if model is None:
        return RunnableLambda(lambda x: x["question"])
    rewrite = CONDENSE_PROMPT | model | StrOutputParser()
    branch = RunnableBranch((lambda x: bool(x["history"]), rewrite), RunnableLambda(lambda x: x["question"]))
    # strip quotes/whitespace; fall back to the original question if the rewrite came back empty
    return RunnableLambda(lambda x: branch.invoke(x).strip().strip('"').strip() or x["question"])


def _as_rag_answer(value) -> RagAnswer:
    if isinstance(value, RagAnswer):
        return value
    if isinstance(value, dict) and value.get("answer"):
        return RagAnswer(answer=str(value["answer"]), source_ids=[i for i in value.get("source_ids", []) if isinstance(i, int)])
    raise ValueError("model returned no structured answer")


def build_generator(model: BaseChatModel | None, prompt: ChatPromptTemplate) -> Runnable:
    """{question, history, context, ...prompt variables} -> RagAnswer.

    Structured output ({answer, source_ids}) when the model supports it; plain text (citations parsed from
    the `[n]` markers) when it doesn't or when it fails to produce the structure.
    """
    if model is None:

        def _unconfigured(_: dict):
            raise LLMNotConfiguredError("The AI assistant isn't configured on this server yet.")

        return RunnableLambda(_unconfigured)
    text_chain = prompt | model | StrOutputParser() | RunnableLambda(lambda t: RagAnswer(answer=t.strip()))
    structured = structured_runnable(model, RagAnswer)
    if structured is None:
        return text_chain
    structured_chain = prompt | structured | RunnableLambda(_as_rag_answer)
    return structured_chain.with_fallbacks([text_chain], exceptions_to_handle=(OutputParserException, ValueError))


def build_rag_chain(
    retriever: BaseRetriever, model: BaseChatModel | None, settings: Settings, on_stage: StageCallback | None = None
) -> Runnable:
    """Compose the chain. Input: {"question": str, "history": list[BaseMessage]}. Output: RagResult."""
    condense = build_condense_step(model)
    generate = build_generator(model, ANSWER_PROMPT)

    def _retrieve(x: dict) -> list:
        emit(on_stage, "searching_documents")
        return retriever.invoke(x["search_query"])

    def _no_info(x: dict) -> RagResult:
        return RagResult(NO_INFO_ANSWER, [], x["documents"], False, x["search_query"])

    def _answer(x: dict) -> RagResult:
        emit(on_stage, "generating")
        out: RagAnswer = generate.invoke({"question": x["question"], "history": x["history"], "context": x["context"]})
        answer = out.answer.strip()
        if not answer:
            raise OutputParserException("empty answer")
        text, cited = resolve_citations(answer, x["sources"], out.source_ids)
        return RagResult(text or answer, cited, x["documents"], True, x["search_query"])

    def _context(x: dict) -> dict:
        text, sources = format_context(x["documents"], settings.max_context_chars)
        return {"context": text, "sources": sources}

    return (
        RunnablePassthrough.assign(search_query=condense)
        | RunnablePassthrough.assign(documents=RunnableLambda(_retrieve))
        | RunnablePassthrough.assign(_ctx=RunnableLambda(_context))
        | RunnableLambda(lambda x: {**x, **x["_ctx"]})
        | RunnableBranch((lambda x: not x["documents"], RunnableLambda(_no_info)), RunnableLambda(_answer))
    )


def answer_question(
    db: Database,
    embedder: Embedder,
    model: BaseChatModel | None,
    settings: Settings,
    project_id: ObjectId,
    question: str,
    history: list[BaseMessage] | None = None,
    on_stage: StageCallback | None = None,
) -> RagResult:
    """Answer `question` from ONE project's documents. The caller must already have checked ownership."""
    retriever = MongoVectorRetriever(db=db, embedder=embedder, settings=settings, project_id=project_id)
    chain = build_rag_chain(retriever, model, settings, on_stage)
    try:
        return chain.invoke({"question": question, "history": history or []})
    except DomainError:
        raise  # embedding / vector search / not-configured errors already carry safe messages
    except Exception as exc:  # anything else came from the LLM layer
        raise translate_llm_error(exc) from exc
