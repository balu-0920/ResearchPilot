"""A small thread-safe in-memory TTL + LRU cache (no Redis: the app runs as one process and the cached values are cheap to
rebuild; a distributed cache would add a service to operate for no measurable gain here).

WHAT IS CACHED, AND WHY IT IS SAFE
* query embeddings    - a pure function of the question text.
* web search results  - public data keyed by provider + normalised query + result count.
* fetched web pages   - public pages keyed by normalised URL.
Nothing user-specific is cached: no document chunks, no retrieval results, no answers. Research answers are deliberately NOT
cached, because they depend on a project's documents and a session's history, and sharing them could leak one user's data to
another. (Retrieval stays fresh too: an uploaded or deleted document takes effect immediately.)
"""
import threading
import time
from collections import OrderedDict
from typing import Any, Callable

from app.core import telemetry

_MISSING = object()


class TTLCache:
    def __init__(self, ttl_seconds: float, max_entries: int, clock: Callable[[], float] = time.monotonic, name: str = "cache"):
        self.name = name
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self._clock = clock
        self._data: OrderedDict[Any, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: Any, default: Any = None) -> Any:
        now = self._clock()
        with self._lock:
            item = self._data.get(key, _MISSING)
            if item is _MISSING or item[0] <= now:
                if item is not _MISSING:
                    del self._data[key]
                self.misses += 1
                telemetry.count(cache_misses=1)
                return default
            self._data.move_to_end(key)
            self.hits += 1
            telemetry.count(cache_hits=1)
            return item[1]

    def set(self, key: Any, value: Any) -> None:
        with self._lock:
            self._data[key] = (self._clock() + self.ttl, value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)  # least recently used

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        return len(self._data)

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"name": self.name, "entries": len(self._data), "hits": self.hits, "misses": self.misses,
                "hit_rate": round(self.hits / total, 3) if total else None}


class CachedEmbedder:
    """Wraps an Embedder: repeated *query* embeddings come from the cache. Document embedding is never cached (it runs
    once per upload and the texts are user content)."""

    def __init__(self, inner, cache: TTLCache):
        self._inner = inner
        self._cache = cache
        self.dimension = inner.dimension

    def embed_query(self, query: str) -> list[float]:
        key = " ".join(query.split())
        hit = self._cache.get(key)
        if hit is not None:
            return list(hit)
        vector = self._inner.embed_query(query)
        self._cache.set(key, tuple(vector))
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._inner.embed_documents(texts)

    def __getattr__(self, name: str):  # `loaded`, `load`, model_name ... of the real service
        return getattr(self._inner, name)
