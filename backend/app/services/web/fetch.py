"""Downloading one web page, safely.

Search results come from a third party, so each URL is treated as untrusted: only http/https on the
standard ports, only public IP addresses (no localhost / private networks / cloud metadata), redirects are
followed manually and re-checked at every hop, and the download has a time and size limit.
A failure raises FetchError with a short reason; callers skip that page and carry on.

Known limit: the hostname is resolved for the check and again by the HTTP client, so a hostile DNS server
could in theory answer differently the second time (DNS rebinding). Running the backend without access to
internal networks is the real defence; this check is the first layer.
"""
import ipaddress
import logging
import socket
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urljoin, urlsplit

import httpx

from app.services.web.errors import FetchError

logger = logging.getLogger("researchpilot.web.fetch")

USER_AGENT = "ResearchPilotBot/1.0 (research assistant; fetches pages a search returned)"
_ALLOWED_PORTS = {None, 80, 443}
_MAX_REDIRECTS = 3
_HTML_TYPES = ("text/html", "application/xhtml+xml")


def default_resolver(host: str, port: int) -> list[str]:
    return [info[4][0] for info in socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)]


@dataclass
class FetchedPage:
    url: str  # final URL after redirects
    html: str


class PageFetcher:
    def __init__(
        self,
        *,
        timeout: float = 10.0,
        max_bytes: int = 2_000_000,
        client: httpx.Client | None = None,
        resolver: Callable[[str, int], list[str]] = default_resolver,
    ):
        self._client = client or httpx.Client(follow_redirects=False, headers={"User-Agent": USER_AGENT})
        self._timeout = timeout
        self._max_bytes = max_bytes
        self._resolve = resolver

    def check_url(self, url: str) -> None:
        """Raise FetchError unless `url` is a public http(s) URL."""
        try:
            parts = urlsplit(url)
            port = parts.port
        except ValueError:
            raise FetchError("The link isn't a valid URL.") from None
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise FetchError("The link isn't a valid web URL.")
        if port not in _ALLOWED_PORTS:
            raise FetchError("The link uses a port that isn't allowed.")
        host = parts.hostname
        try:
            addresses = [host] if _is_ip(host) else self._resolve(host, port or (443 if parts.scheme == "https" else 80))
        except OSError:
            raise FetchError("The website's address couldn't be found.") from None
        if not addresses:
            raise FetchError("The website's address couldn't be found.")
        for address in addresses:
            if not ipaddress.ip_address(address.split("%")[0]).is_global:
                raise FetchError("The link points to a private or internal address.")

    def fetch(self, url: str) -> FetchedPage:
        current = url
        for _ in range(_MAX_REDIRECTS + 1):
            self.check_url(current)
            try:
                with self._client.stream(
                    "GET", current, timeout=self._timeout, headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"}
                ) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        location = response.headers.get("location")
                        if not location:
                            raise FetchError("The website redirected without a destination.")
                        current = urljoin(current, location)
                        continue
                    return FetchedPage(current, self._read(response))
            except FetchError:
                raise
            except httpx.TimeoutException:
                raise FetchError("The website took too long to respond.") from None
            except httpx.HTTPError as exc:
                logger.info("page fetch failed: %s", type(exc).__name__)
                raise FetchError("The website couldn't be reached.") from None
        raise FetchError("The website redirected too many times.")

    def _read(self, response: httpx.Response) -> str:
        status = response.status_code
        if status in (401, 403, 429, 451):
            raise FetchError("The website blocked the request.")
        if status in (404, 410):
            raise FetchError("The page no longer exists.")
        if status >= 400:
            raise FetchError("The website returned an error.")
        ctype = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype and ctype not in _HTML_TYPES and ctype != "text/plain":
            raise FetchError("The link isn't a web page (it may be a PDF or a file).")
        chunks, size = [], 0
        for chunk in response.iter_bytes():
            size += len(chunk)
            if size > self._max_bytes:  # keep what fits; the parser will cut the text down further anyway
                chunks.append(chunk[: max(0, len(chunk) - (size - self._max_bytes))])
                break
            chunks.append(chunk)
        data = b"".join(chunks)
        if not data.strip():
            raise FetchError("The page was empty.")
        return data.decode(response.encoding or "utf-8", errors="replace")


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False
