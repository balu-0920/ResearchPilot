"""Test doubles for the web layer: a scripted search provider and a page fetcher on an HTTP mock transport."""
import httpx

from app.core.config import Settings
from app.services.web.errors import WebSearchError
from app.services.web.fetch import PageFetcher
from app.services.web.models import WebResult
from app.services.web.service import WebResearchService

PUBLIC_IP = "93.184.216.34"


def article(title: str, body: str, date: str | None = "2026-03-01") -> str:
    meta = f'<meta property="article:published_time" content="{date}">' if date else ""
    return (
        f"<html><head><title>{title}</title>{meta}</head><body><nav><ul><li>Home</li><li>Pricing</li></ul></nav>"
        f"<article><h1>{title}</h1><p>{body}</p><p>{body} Further details follow in this second paragraph of the page.</p></article>"
        "<footer>Copyright all rights reserved by the publisher</footer></body></html>"
    )


RAG_RESULTS = [
    WebResult("Latest RAG developments", "https://example.org/rag-news", "Retrieval augmented generation research keeps moving toward hybrid retrieval and evaluation.", "Example News", "2026-03-01"),
    WebResult("RAG limitations explained", "https://research.example.com/rag-limits", "Limitations of RAG include retrieval errors, long context costs and stale indexes in production systems.", "", "2026-02-10"),
    WebResult("Official RAG guide", "https://docs.example.net/guide", "The official guide describes retrieval augmented generation pipelines and evaluation practices in detail.", "Docs", None),
]

PAGES = {
    "https://example.org/rag-news": article("Latest RAG developments", "Hybrid retrieval and reranking are the main recent developments in retrieval augmented generation."),
    "https://research.example.com/rag-limits": article("RAG limitations explained", "The main limitations of retrieval augmented generation are retrieval errors and stale indexes.", "2026-02-10"),
    "https://docs.example.net/guide": article("Official RAG guide", "The official guide documents how retrieval augmented generation pipelines are built and evaluated.", None),
}


class FakeSearchProvider:
    name = "fake"

    def __init__(self, results=None, error: Exception | None = None):
        self.results = list(RAG_RESULTS if results is None else results)
        self.error = error
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, max_results: int):
        self.calls.append((query, max_results))
        if self.error:
            raise self.error
        return self.results[:max_results]


class PageServer:
    """Serves `pages` (url -> html); a value that is an int is an HTTP status, an Exception is raised."""

    def __init__(self, pages=None):
        self.pages = dict(PAGES if pages is None else pages)
        self.requests: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        value = self.pages.get(url) or self.pages.get(url.rstrip("/"))
        if isinstance(value, Exception):
            raise value
        if isinstance(value, int):
            return httpx.Response(value, text="blocked")
        if value is None:
            return httpx.Response(404)
        return httpx.Response(200, text=value, headers={"content-type": "text/html; charset=utf-8"})


def make_fetcher(server: PageServer, **kw) -> PageFetcher:
    client = httpx.Client(transport=httpx.MockTransport(server), follow_redirects=False)
    return PageFetcher(client=client, resolver=lambda host, port: [PUBLIC_IP], **kw)


def make_web_service(settings: Settings, provider=None, server: PageServer | None = None, **overrides):
    """Returns (service, provider, server) so tests can inspect calls."""
    provider = provider or FakeSearchProvider()
    server = server or PageServer()
    s = settings.model_copy(update=overrides) if overrides else settings
    return WebResearchService(s, provider, make_fetcher(server)), provider, server


__all__ = ["FakeSearchProvider", "PageServer", "WebSearchError", "make_fetcher", "make_web_service", "PAGES", "RAG_RESULTS"]
