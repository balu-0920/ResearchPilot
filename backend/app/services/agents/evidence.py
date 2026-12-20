"""The agent's normalised evidence structure and the text helpers the deterministic tools share.

Evidence items come only from retrieval (MongoDB chunks, search results, fetched pages). Ids are derived from the
retrieved identity (chunk id / URL), never produced by a model, so nothing downstream can invent one.
"""
import hashlib
import re
from typing import Literal

from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
    """Normalised view of one retrieved passage or page."""

    id: str
    source_type: Literal["document", "web"]
    title: str
    content: str
    url: str | None = None
    document_id: str | None = None
    page: int | None = None
    relevance_score: float | None = None
    retrieved_at: str | None = None
    published_date: str | None = None


def evidence_id(item: dict) -> str:
    """Stable id from the retrieved identity: `d-<hash of chunk id>` or `w-<hash of url>`."""
    if item.get("source_type") == "web":
        return "w-" + hashlib.sha1(str(item.get("url")).encode()).hexdigest()[:8]
    return "d-" + hashlib.sha1(str(item.get("chunk_id")).encode()).hexdigest()[:8]


def to_item(e: dict) -> EvidenceItem:
    web = e.get("source_type") == "web"
    return EvidenceItem(
        id=evidence_id(e), source_type="web" if web else "document",
        title=(e.get("title") if web else e.get("filename")) or "Untitled", content=e.get("content") or "",
        url=e.get("url") if web else None, document_id=None if web else e.get("document_id"),
        page=None if web else e.get("page"), relevance_score=None if web else e.get("score"),
        retrieved_at=e.get("retrieved_at") if web else None, published_date=e.get("published_date") if web else None,
    )


def evidence_items(evidence: list[dict]) -> list[EvidenceItem]:
    return [to_item(e) for e in evidence]


def source_key(item: EvidenceItem) -> str:
    """What counts as one *source*: a document file, or a web URL (several chunks of a file are one source)."""
    return f"doc:{item.document_id}" if item.source_type == "document" else f"web:{item.url}"


from app.services.text_analysis import NEGATIONS, STOP, coverage, is_negative, numbers, sentences, tokens  # noqa: F401  (re-exported)
