"""Web research: search, pick pages, read them, return LangChain Documents.

    query -> provider.search -> normalise / de-duplicate / filter -> fetch top pages (in parallel)
          -> parse -> de-duplicate content -> Documents (page text, or the provider snippet as a fallback)

A page that fails is skipped (its snippet is used if there is one); only a failing *search* fails the request.
Nothing is stored: web content is temporary and never goes into MongoDB.
"""
import hashlib
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from langchain_core.documents import Document

from app.core.config import Settings
from app.core import telemetry
from app.core.exceptions import InvalidInputError
from app.services.web.errors import FetchError
from app.services.web.fetch import PageFetcher
from app.services.web.models import WebResearch, WebResult
from app.services.web.parser import parse_html
from app.services.web.search import SearchProvider, domain_of, require_provider

logger = logging.getLogger("researchpilot.web")

MAX_QUERY_CHARS = 400
_MIN_SNIPPET_CHARS = 40


def web_document(result: WebResult, text: str, kind: str, retrieved_at: datetime, published: str | None = None) -> Document:
    """A web source as a LangChain Document. `kind` is "page" (text of the page) or "snippet" (search snippet only)."""
    return Document(
        page_content=text,
        metadata={
            "source_type": "web",
            "title": result.title,
            "url": result.url,
            "domain": domain_of(result.url),
            "published_date": published or result.published_date,
            "retrieved_at": retrieved_at.isoformat(),
            "content_kind": kind,
            "snippet": (result.snippet or text)[:300],
        },
    )


def _fingerprint(text: str) -> str:
    return hashlib.sha1(re.sub(r"\W+", " ", text.lower()).strip()[:400].encode()).hexdigest()


class WebResearchService:
    def __init__(
        self, settings: Settings, provider: SearchProvider | None, fetcher: PageFetcher | None = None,
        search_cache=None, page_cache=None,
    ):
        # Optional TTL caches (public data only: search results by query, parsed pages by URL). See services/cache.py.
        self._search_cache = search_cache
        self._page_cache = page_cache
        self._settings = settings
        self._provider = provider
        self._fetcher = fetcher or PageFetcher(timeout=settings.web_timeout_seconds, max_bytes=settings.web_max_page_bytes)

    @property
    def configured(self) -> bool:
        return self._provider is not None

    # ---- step 1: search ---------------------------------------------------
    def search(self, query: str, max_results: int | None = None) -> list[WebResult]:
        """Normalised, de-duplicated, filtered results (at most `max_results`, capped by MAX_SEARCH_RESULTS)."""
        query = (query or "").strip()
        if not query:
            raise InvalidInputError("The search query must not be empty.")
        if len(query) > MAX_QUERY_CHARS:
            raise InvalidInputError(f"The search query is too long (at most {MAX_QUERY_CHARS} characters).")
        limit = min(max_results or self._settings.max_search_results, self._settings.max_search_results)
        provider = require_provider(self._provider)
        key = (type(provider).__name__, " ".join(query.lower().split()), limit)
        if self._search_cache is not None:
            cached = self._search_cache.get(key)
            if cached is not None:
                return list(cached)
        with telemetry.timed("web_search"):
            raw = provider.search(query, limit)  # exactly one provider call per request
        results = self._clean(raw)[:limit]
        if self._search_cache is not None and results:  # an empty result is not cached: it may be a transient problem
            self._search_cache.set(key, tuple(results))
        return results

    @staticmethod
    def _clean(results: list[WebResult]) -> list[WebResult]:
        seen_urls: set[str] = set()
        kept: list[WebResult] = []
        for r in results:
            if r.url in seen_urls:
                continue  # duplicate URL
            if not (r.snippet or r.content):
                continue  # nothing to judge or use it by
            seen_urls.add(r.url)
            kept.append(r)
        # Results with a useful snippet first; the provider's own order is kept within each group.
        kept.sort(key=lambda r: len(r.snippet or r.content) < _MIN_SNIPPET_CHARS)
        return kept

    # ---- step 2: read pages -------------------------------------------------
    def read(self, results: list[WebResult]) -> WebResearch:
        """Fetch the top pages, extract text, build Documents. Never raises for a bad page."""
        s = self._settings
        now = datetime.now(timezone.utc)
        out = WebResearch(results=list(results), retrieved_at=now)
        to_fetch = results[: s.max_pages_to_fetch]

        def work(r: WebResult):
            try:
                if self._page_cache is not None:
                    cached = self._page_cache.get(r.url)
                    if cached is not None:
                        return r, cached, None
                page = self._fetcher.fetch(r.url)
                parsed = parse_html(page.html, s.max_content_per_page)
                if self._page_cache is not None and parsed.text.strip():
                    self._page_cache.set(r.url, parsed)
                return r, parsed, None
            except FetchError as exc:
                return r, None, exc.reason
            except Exception as exc:  # a parser bug must not take the request down either
                logger.warning("unexpected page error: %s", type(exc).__name__)
                return r, None, "The page couldn't be read."

        outcomes = {}
        if to_fetch:
            with telemetry.timed("web_fetch"), ThreadPoolExecutor(max_workers=len(to_fetch)) as pool:
                for r, parsed, error in pool.map(work, to_fetch):
                    outcomes[r.url] = (parsed, error)

        fingerprints: set[str] = set()
        for r in results:
            parsed, error = outcomes.get(r.url, (None, None))
            document = None
            if parsed is not None and parsed.text.strip():
                fp = _fingerprint(parsed.text)
                if fp in fingerprints:
                    continue  # same content under another URL
                fingerprints.add(fp)
                out.pages_read += 1
                document = web_document(r, parsed.text, "page", now, parsed.published_date)
                if parsed.title and r.title == domain_of(r.url):
                    document.metadata["title"] = parsed.title  # provider gave no title
            else:
                if r.url in outcomes:
                    out.pages_failed += 1
                    logger.info("web page skipped (%s): %s", error or "no readable text", r.url)
                fallback = (r.content or r.snippet)[: s.max_content_per_page]
                if len(fallback) >= _MIN_SNIPPET_CHARS:
                    fp = _fingerprint(fallback)
                    if fp in fingerprints:
                        continue
                    fingerprints.add(fp)
                    document = web_document(r, fallback, "snippet", now)
            if document is not None:
                out.documents.append(document)

        if out.pages_failed:
            n = out.pages_failed
            out.warnings.append(f"{n} web page{'s' if n != 1 else ''} couldn't be read; search snippets were used for {'those' if n != 1 else 'it'} where available.")
        return out

    def research(self, query: str) -> WebResearch:
        return self.read(self.search(query))
