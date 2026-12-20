"""Combine document passages and web pages into ONE numbered context, keeping the source type visible.

    DOCUMENT SOURCES:            WEB SOURCES:
    [Source 1] (a.pdf, page 4)   [Source 2] (web)
    Content: ...                 Title: ... / URL: ... / Content: ...

Numbers run continuously across both groups. The mapping number -> real source is returned as
`ResearchSource` objects built from retrieved metadata; the model only ever sees the numbers.
"""
from langchain_core.documents import Document

from app.services.guardrails import sanitize_untrusted
from app.services.research.models import ResearchSource


def _neutralise(text: str, origin: str = "web") -> str:
    """Retrieved text is DATA: it must not forge a "[Source n]" block or carry instructions (see guardrails.injection)."""
    return sanitize_untrusted(text, origin)


def _preview(text: str, limit: int = 240) -> str:
    """A short, sanitised excerpt of a retrieved passage for display next to a citation."""
    clean = " ".join(_neutralise(text, "document").split())
    return clean if len(clean) <= limit else clean[:limit].rsplit(" ", 1)[0] + "…"


def _document_block(index: int, doc: Document) -> tuple[str, ResearchSource]:
    meta = doc.metadata
    filename, page = meta.get("filename", "unknown"), meta.get("page")
    where = f"{filename}, page {page}" if page else filename
    block = f"[Source {index}] ({where})\nContent: {_neutralise(doc.page_content, 'document')}\n[End of Source {index}]"
    source = ResearchSource(
        index=index,
        type="document",
        title=filename,
        document_id=meta["document_id"],
        chunk_id=meta["chunk_id"],
        filename=filename,
        page=page,
        score=float(meta.get("score", 0.0)),
        snippet=_preview(doc.page_content),  # short excerpt for the source preview in the UI (the user's own document text)
    )
    return block, source


def _web_block(index: int, doc: Document) -> tuple[str, ResearchSource]:
    meta = doc.metadata
    kind = "snippet only" if meta.get("content_kind") == "snippet" else "page text"
    lines = [f"[Source {index}] (web)", f"Title: {_neutralise(meta['title'])}", f"URL: {meta['url']}"]
    if meta.get("published_date"):
        lines.append(f"Published: {meta['published_date']}")
    lines += [f"Content type: {kind}", f"Content: {_neutralise(doc.page_content)}", f"[End of Source {index}]"]
    source = ResearchSource(
        index=index,
        type="web",
        title=meta["title"],
        url=meta["url"],
        domain=meta.get("domain"),
        published_date=meta.get("published_date"),
        retrieved_at=meta.get("retrieved_at"),
        snippet=meta.get("snippet"),
    )
    return "\n".join(lines), source


def _fill(docs: list[Document], make, start: int, budget: int) -> tuple[list[str], list[ResearchSource], int]:
    blocks, sources, used = [], [], 0
    for doc in docs:
        block, source = make(start + len(sources), doc)
        if blocks and used + len(block) > budget:
            break
        blocks.append(block)
        sources.append(source)
        used += len(block)
    return blocks, sources, used


def combine_context(document_docs: list[Document], web_docs: list[Document], max_chars: int) -> tuple[str, list[ResearchSource]]:
    """(context_text, sources). Both kinds share `max_chars`; documents get half when the web is present too."""
    both = bool(document_docs) and bool(web_docs)
    doc_blocks, doc_sources, used = _fill(document_docs, _document_block, 1, max_chars // 2 if both else max_chars)
    web_blocks, web_sources, _ = _fill(web_docs, _web_block, len(doc_sources) + 1, max_chars - used)

    parts = []
    if doc_blocks:
        parts.append("DOCUMENT SOURCES:\n\n" + "\n\n".join(doc_blocks))
    if web_blocks:
        parts.append("WEB SOURCES:\n\n" + "\n\n".join(web_blocks))
    return "\n\n".join(parts), doc_sources + web_sources
