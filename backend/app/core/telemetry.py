"""Per-request operational counters: LLM calls, tool calls, retrieval / web-search / web-fetch latency.

A `Telemetry` object is created by the request middleware and held in a context variable. It is shared BY REFERENCE, so
worker threads started with a copy of the context (FastAPI's thread pool, LangGraph nodes) update the same object.
It stores numbers only, never text: no questions, document content, prompts or model reasoning.
"""
import contextvars
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from langchain_core.callbacks import BaseCallbackHandler


@dataclass
class Telemetry:
    llm_calls: int = 0
    tool_calls: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    latency_ms: dict[str, float] = field(default_factory=dict)  # kind -> total milliseconds
    counts: dict[str, int] = field(default_factory=dict)  # kind -> number of operations
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, kind: str, ms: float) -> None:
        with self._lock:
            self.latency_ms[kind] = self.latency_ms.get(kind, 0.0) + ms
            self.counts[kind] = self.counts.get(kind, 0) + 1

    def add(self, **increments: int) -> None:
        with self._lock:
            for key, n in increments.items():
                setattr(self, key, getattr(self, key) + n)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "llm_calls": self.llm_calls, "tool_calls": self.tool_calls,
                "cache_hits": self.cache_hits, "cache_misses": self.cache_misses,
                "retrieval_ms": round(self.latency_ms.get("retrieval", 0.0), 1), "retrieval_calls": self.counts.get("retrieval", 0),
                "web_search_ms": round(self.latency_ms.get("web_search", 0.0), 1), "web_search_calls": self.counts.get("web_search", 0),
                "web_fetch_ms": round(self.latency_ms.get("web_fetch", 0.0), 1), "web_fetch_calls": self.counts.get("web_fetch", 0),
            }


_current: contextvars.ContextVar[Telemetry | None] = contextvars.ContextVar("telemetry", default=None)


def start() -> Telemetry:
    """Begin collecting for the current request (or run) and return the collector."""
    t = Telemetry()
    _current.set(t)
    return t


def current() -> Telemetry | None:
    return _current.get()


@contextmanager
def timed(kind: str):
    """Time a block and add it to the current collector (no-op when none is active)."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        t = _current.get()
        if t is not None:
            t.record(kind, (time.perf_counter() - t0) * 1000)


def count(**increments: int) -> None:
    t = _current.get()
    if t is not None:
        t.add(**increments)


class LLMCallCounter(BaseCallbackHandler):
    """LangChain callback: counts model invocations (pass in the graph's `config["callbacks"]`).

    The Telemetry is captured at construction so the count is right even when LangChain runs the callback in a thread
    that did not inherit the request context.
    """

    def __init__(self, telemetry: Telemetry | None = None):
        self._telemetry = telemetry or _current.get()

    def _hit(self) -> None:
        if self._telemetry is not None:
            self._telemetry.add(llm_calls=1)

    def on_chat_model_start(self, *args, **kwargs) -> None:  # noqa: D401
        self._hit()

    def on_llm_start(self, *args, **kwargs) -> None:
        self._hit()
