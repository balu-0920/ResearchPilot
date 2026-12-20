"""Search providers. Each turns a query into normalised `WebResult`s; nothing else.

Providers are thin `httpx` calls on purpose (instead of pulling in a LangChain community package): the
request/response shapes are small, and the provider stays selectable with WEB_SEARCH_PROVIDER.
"""
import logging
import re
from datetime import datetime
from typing import Protocol
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from app.core.config import Settings
from app.services.web.errors import WebSearchError, WebSearchNotConfiguredError
from app.services.web.models import WebResult

logger = logging.getLogger("researchpilot.web.search")

_TRACKING = re.compile(r"^(utm_|fbclid$|gclid$|mc_|ref$|ref_src$)")


def normalize_url(url: str) -> str | None:
    """A canonical http(s) URL (no fragment, no tracking parameters), or None if it isn't a usable web URL."""
    try:
        parts = urlsplit((url or "").strip())
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not _TRACKING.match(k.lower())])
    netloc = parts.netloc.lower()
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), netloc, path, query, ""))


def domain_of(url: str) -> str:
    host = urlsplit(url).hostname or ""
    return host.removeprefix("www.")


_DATE_FORMATS = ("%Y-%m-%d", "%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y", "%Y/%m/%d")


def normalize_date(value) -> str | None:
    """ISO date (YYYY-MM-DD) when the provider's date can be parsed, else the trimmed original, else None."""
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        pass
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    return raw[:40]  # e.g. "3 days ago": kept as given


def _text(value, limit: int) -> str:
    return re.sub(r"\s+", " ", value).strip()[:limit] if isinstance(value, str) else ""


def _make_result(title, url, snippet, source, date, content="") -> WebResult | None:
    clean_url = normalize_url(url) if isinstance(url, str) else None
    if clean_url is None:
        return None  # not a web URL: never shown, never fetched
    domain = domain_of(clean_url)
    return WebResult(
        title=_text(title, 300) or domain,
        url=clean_url,
        snippet=_text(snippet, 600),
        source=_text(source, 100) or domain,
        published_date=normalize_date(date),
        content=_text(content, 20000),
    )


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, max_results: int) -> list[WebResult]: ...


class _HttpProvider:
    name = "provider"

    def __init__(self, api_key: str, client: httpx.Client, timeout: float):
        self._key = api_key
        self._client = client
        self._timeout = timeout

    def _post(self, url: str, headers: dict, payload: dict) -> dict:
        try:
            response = self._client.post(url, headers=headers, json=payload, timeout=self._timeout)
        except httpx.TimeoutException:
            logger.error("%s search timed out", self.name)
            raise WebSearchError("The web search took too long to respond. Please try again.") from None
        except httpx.HTTPError as exc:
            logger.error("%s search unreachable: %s", self.name, type(exc).__name__)
            raise WebSearchError("Couldn't reach the web search service. Please try again.") from None
        status = response.status_code
        if status in (401, 403):
            logger.error("%s search rejected the API key (status %s)", self.name, status)
            raise WebSearchError("The web search service rejected the server's credentials. Contact the administrator.")
        if status == 429:
            raise WebSearchError("The web search service is rate limiting requests. Please try again in a moment.")
        if status >= 400:
            logger.error("%s search failed (status %s)", self.name, status)
            raise WebSearchError("The web search service returned an error. Please try again.")
        try:
            body = response.json()
        except ValueError:
            raise WebSearchError("The web search service returned an unreadable response.") from None
        if not isinstance(body, dict):
            raise WebSearchError("The web search service returned an unreadable response.")
        return body


class TavilyProvider(_HttpProvider):
    """https://docs.tavily.com/documentation/api-reference/endpoint/search"""

    name = "tavily"
    url = "https://api.tavily.com/search"

    def search(self, query: str, max_results: int) -> list[WebResult]:
        body = self._post(
            self.url,
            {"Authorization": f"Bearer {self._key}"},
            {"query": query, "max_results": max_results, "search_depth": "basic", "topic": "general"},
        )
        out = []
        for item in body.get("results") or []:
            if isinstance(item, dict):
                r = _make_result(item.get("title"), item.get("url"), item.get("content"), None, item.get("published_date"))
                if r:
                    out.append(r)
        return out


class SerperProvider(_HttpProvider):
    """Serper.dev Google Search API (POST /search, X-API-KEY header)."""

    name = "serper"
    url = "https://google.serper.dev/search"

    def search(self, query: str, max_results: int) -> list[WebResult]:
        body = self._post(self.url, {"X-API-KEY": self._key}, {"q": query, "num": max_results})
        out = []
        for item in body.get("organic") or []:
            if isinstance(item, dict):
                r = _make_result(item.get("title"), item.get("link"), item.get("snippet"), None, item.get("date"))
                if r:
                    out.append(r)
        return out


_PROVIDERS = {"tavily": TavilyProvider, "serper": SerperProvider}


def build_provider(settings: Settings, client: httpx.Client | None = None) -> SearchProvider | None:
    """The configured provider, or None when web search isn't configured."""
    if not settings.web_search_provider or settings.web_search_api_key is None:
        return None
    return _PROVIDERS[settings.web_search_provider](
        settings.web_search_api_key.get_secret_value(), client or httpx.Client(), settings.web_timeout_seconds
    )


def require_provider(provider: SearchProvider | None) -> SearchProvider:
    if provider is None:
        raise WebSearchNotConfiguredError("Web search isn't configured on this server yet.")
    return provider
