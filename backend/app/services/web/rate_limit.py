"""A deliberately simple in-memory limiter for requests that use the external search API.

Per user, sliding window, per process. It protects the search quota from accidental loops (a stuck
client, a double submit); it is not a distributed rate limiter.
"""
import threading
import time
from collections import defaultdict, deque

from app.core.exceptions import RateLimitedError


class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: float = 60.0, clock=time.monotonic, label: str = "web research"):
        self.max_requests = max_requests
        self.window = window_seconds
        self.label = label
        self._clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        """Record a request or raise RateLimitedError."""
        now = self._clock()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.max_requests:
                wait = max(1, int(self.window - (now - hits[0])) + 1)
                raise RateLimitedError(f"Too many {self.label} requests. Please wait {wait} seconds and try again.", wait)
            hits.append(now)
            if len(self._hits) > 10_000:  # bound memory: forget users whose window has fully expired
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] >= self.window]:
                    self._hits.pop(k, None)
