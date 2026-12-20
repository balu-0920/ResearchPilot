"""Helpers shared by the nodes: evidence conversion, history conversion, trace entries, heuristics."""
import re
from app.services.guardrails import sanitize_untrusted
from datetime import date

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.core.exceptions import RateLimitedError, ServiceUnavailableError

# ----------------------------------------------------------------------------- evidence ---
_WEB_FIELDS = ("title", "url", "domain", "published_date", "retrieved_at", "content_kind", "snippet")
_DOC_FIELDS = ("document_id", "filename", "page", "chunk_id", "score", "project_id")


def document_to_evidence(doc: Document) -> dict:
    """A retrieved LangChain Document -> the normalised, JSON-serializable evidence item kept in the state."""
    meta = doc.metadata
    if meta.get("source_type") == "web":
        return {"source_type": "web", "content": doc.page_content, **{k: meta.get(k) for k in _WEB_FIELDS}}
    return {"source_type": "document", "content": doc.page_content, **{k: meta.get(k) for k in _DOC_FIELDS}}


def evidence_to_document(item: dict) -> Document:
    """The inverse, so the existing context combiner (which works on Documents) can be reused as is."""
    return Document(page_content=item["content"], metadata={k: v for k, v in item.items() if k != "content"})


def digest(evidence: list[dict], per_item: int = 350) -> str:
    """Short numbered excerpts for the evidence evaluator (cheaper than sending the full context)."""
    lines = []
    for i, item in enumerate(evidence, 1):
        if item["source_type"] == "web":
            head = f"web | {sanitize_untrusted(str(item.get('title')), 'web')} | {item.get('domain')} | {item.get('published_date') or 'no date'}"
        else:
            head = f"document | {item.get('filename')}" + (f" p.{item['page']}" if item.get("page") else "")
        # Retrieved text is untrusted data (guardrails.injection): sanitise before it goes into any prompt.
        lines.append(f"[{i}] {head}\n{sanitize_untrusted(re.sub(chr(10), ' ', item['content'])[:per_item], item['source_type'])}")
    return "\n\n".join(lines) or "(no evidence was retrieved)"


# ----------------------------------------------------------------------------- history ---
def history_to_dicts(messages: list[BaseMessage]) -> list[dict]:
    return [{"role": "user" if m.type == "human" else "assistant", "content": str(m.content)} for m in messages]


def history_to_messages(history: list[dict]) -> list[BaseMessage]:
    return [HumanMessage(h["content"]) if h["role"] == "user" else AIMessage(h["content"]) for h in history]


# ------------------------------------------------------------------------------- trace ---
def step(name: str, status: str = "completed", detail: str | None = None, summary: str | None = None) -> dict:
    """One high-level trace entry. `detail` is a count or label ("3 passages"), `summary` one plain sentence about what
    was done ("Searched the web for ..."); neither is ever model reasoning."""
    entry = {"step": name, "status": status}
    if detail:
        entry["detail"] = detail
    if summary:
        entry["summary"] = summary
    return entry


def error_entry(source: str, exc: Exception) -> dict:
    """A failed branch, as user-safe text plus a kind that decides which HTTP status a total failure gets."""
    message = getattr(exc, "message", None) or "This source couldn't be searched."
    kind = "rate_limited" if isinstance(exc, RateLimitedError) else "unavailable" if isinstance(exc, ServiceUnavailableError) else "upstream"
    entry = {"source": source, "message": message, "kind": kind}
    if isinstance(exc, RateLimitedError):
        entry["retry_after"] = exc.retry_after
    return entry


# -------------------------------------------------------------------------- heuristics ---
_WEB_WORDS = re.compile(
    r"\b(latest|recent|recently|current|currently|news|today|tonight|this (?:year|month|week)|now|up[- ]to[- ]date|"
    r"new developments?|state[- ]of[- ]the[- ]art|trending|20[2-9]\d)\b", re.I)
_DOC_WORDS = re.compile(r"\b(my|uploaded|upload|attached|document|documents|paper|papers|file|files|pdf|report|notes|this (?:paper|document|file))\b", re.I)


def heuristic_plan(question: str, docs_available: bool, web_available: bool) -> dict:
    """Keyword fallback used only when the analyzer LLM can't produce a plan. Deterministic and conservative."""
    wants_web = bool(_WEB_WORDS.search(question))
    wants_docs = bool(_DOC_WORDS.search(question)) or (not wants_web and docs_available)
    return {"use_documents": wants_docs, "use_web": wants_web, "time_sensitive": wants_web, "needs_clarification": False,
            "clarification": None, "standalone_question": question, "reason": "", "source": "heuristic"}


def current_year() -> str:
    return str(date.today().year)


def clean_query(text: str | None, limit: int = 300) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().strip('"').strip()[:limit]
