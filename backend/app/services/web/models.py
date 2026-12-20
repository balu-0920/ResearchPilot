"""Plain objects of the web research layer, independent of FastAPI and MongoDB."""
from dataclasses import dataclass, field
from datetime import datetime

from langchain_core.documents import Document


@dataclass(frozen=True)
class WebResult:
    """A normalised search result. Any provider field may be missing (then it is empty / None)."""

    title: str
    url: str
    snippet: str = ""
    source: str = ""  # site name reported by the provider, else the domain
    published_date: str | None = None
    content: str = ""  # full text if the provider returned it

    def public(self) -> dict:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "source": self.source,
            "published_date": self.published_date,
        }


@dataclass
class WebResearch:
    """Outcome of researching one query: LangChain Documents plus anything worth telling the user."""

    documents: list[Document] = field(default_factory=list)
    results: list[WebResult] = field(default_factory=list)
    pages_read: int = 0
    pages_failed: int = 0
    warnings: list[str] = field(default_factory=list)
    retrieved_at: datetime | None = None
