"""Errors of the web research services. Every `message` is safe to show to users."""
from app.core.exceptions import ServiceUnavailableError, UpstreamError


class WebSearchNotConfiguredError(ServiceUnavailableError):
    pass


class WebSearchError(UpstreamError):
    """The search provider failed (unavailable, timeout, rejected key, rate limit)."""


class FetchError(Exception):
    """One page could not be downloaded or read. Never fails a research request; `reason` is user-safe."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason
