"""Step 9: turn retrieved LangChain Documents into a numbered context block for the prompt.

The numbering ("Source 1", "Source 2", ...) is the ONLY handle the model gets. The application keeps the
mapping from number -> real document/chunk, so the model can't invent filenames or pages.
"""
from dataclasses import dataclass

from langchain_core.documents import Document

from app.services.guardrails import sanitize_untrusted


@dataclass(frozen=True)
class SourceInfo:
    index: int
    chunk_id: str
    document_id: str
    filename: str
    page: int | None
    score: float


def format_context(documents: list[Document], max_chars: int) -> tuple[str, list[SourceInfo]]:
    """Return (context_text, sources). Documents that would exceed `max_chars` are left out."""
    blocks: list[str] = []
    sources: list[SourceInfo] = []
    used = 0
    for doc in documents:
        meta = doc.metadata
        index = len(sources) + 1
        filename, page = meta.get("filename", "unknown"), meta.get("page")
        where = f"{filename}, page {page}" if page else filename
        cleaned = sanitize_untrusted(doc.page_content, "document")
        block = f"[Source {index}] ({where})\n{cleaned}\n[End of Source {index}]"
        if blocks and used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)
        sources.append(
            SourceInfo(index, meta["chunk_id"], meta["document_id"], filename, page, float(meta.get("score", 0.0)))
        )
    return "\n\n".join(blocks), sources
