"""Optional cross-encoder reranking of the fused candidate pool.

A cross-encoder reads (query, passage) together and scores their relevance directly; it is more accurate than comparing two
independent embeddings but far slower, so it only ever sees a small pool (`RERANK_CANDIDATES`).

Production behaviour:
* the model is loaded ONCE per process (lazy, thread-safe) and reused by every request;
* inference is batched and runs under a timeout; the CPU works fine for small pools;
* if the model can't be loaded, errors, or exceeds the timeout, the engine keeps the fused order (a safe fallback) and the reranker
  is skipped for a cool-down so a broken model never adds latency to every question;
* it is OFF unless RERANK_ENABLED=true. Whether it helps depends on your documents: measure it (evaluation CLI) before enabling it.
"""
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Protocol

from app.services.retrieval.types import Candidate

logger = logging.getLogger("researchpilot.reranker")

COOLDOWN_SECONDS = 60.0
MAX_CHARS = 1500  # ~375 tokens: inside the 512-token window of the common cross-encoders


class Scorer(Protocol):
    def predict(self, pairs: list[tuple[str, str]], batch_size: int = ...) -> list[float]: ...


class RerankUnavailable(Exception):
    """status is one of skipped_unavailable | skipped_timeout | skipped_error"""

    def __init__(self, status: str):
        super().__init__(status)
        self.status = status


class CrossEncoderReranker:
    def __init__(self, model_name: str, batch_size: int = 16, timeout_seconds: float = 8.0, scorer: Scorer | None = None):
        self.model_name, self.batch_size, self.timeout = model_name, batch_size, timeout_seconds
        self._scorer = scorer            # injectable (tests, evaluation stand-in)
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rerank")
        self._blocked_until = 0.0
        self.loads = 0

    def _load(self) -> Scorer:
        with self._lock:
            if self._scorer is None:
                from sentence_transformers import CrossEncoder  # optional dependency (already installed with sentence-transformers)

                self._scorer = CrossEncoder(self.model_name, max_length=512)
                self.loads += 1
                logger.info("cross-encoder loaded", extra={"model": self.model_name})
            return self._scorer

    def rerank(self, query: str, candidates: list[Candidate]) -> list[Candidate]:
        """Candidates reordered best first, each with `rerank_score`. Raises RerankUnavailable (the caller keeps its own order)."""
        if len(candidates) < 2:
            return list(candidates)
        if time.monotonic() < self._blocked_until:
            raise RerankUnavailable("skipped_unavailable")
        pairs = [(query, c.text[:MAX_CHARS]) for c in candidates]

        def work() -> list[float]:
            return [float(s) for s in self._load().predict(pairs, batch_size=self.batch_size)]

        future = self._pool.submit(work)
        try:
            scores = future.result(timeout=self.timeout)
        except FutureTimeout:
            self._blocked_until = time.monotonic() + COOLDOWN_SECONDS
            logger.warning("rerank timed out", extra={"seconds": self.timeout})
            raise RerankUnavailable("skipped_timeout") from None
        except ImportError:
            self._blocked_until = time.monotonic() + 10 * COOLDOWN_SECONDS
            logger.warning("rerank unavailable: sentence-transformers is not installed")
            raise RerankUnavailable("skipped_unavailable") from None
        except Exception as exc:
            self._blocked_until = time.monotonic() + COOLDOWN_SECONDS
            logger.warning("rerank failed", extra={"error": type(exc).__name__})
            raise RerankUnavailable("skipped_error") from None
        if len(scores) != len(candidates):
            raise RerankUnavailable("skipped_error")
        for c, s in zip(candidates, scores):
            c.rerank_score = s
        return sorted(candidates, key=lambda c: (-(c.rerank_score or 0.0), c.chunk_id))


_INSTANCES: dict[tuple, CrossEncoderReranker] = {}
_INSTANCES_LOCK = threading.Lock()
_OVERRIDE: CrossEncoderReranker | None = None


def get_reranker(model_name: str, batch_size: int, timeout_seconds: float) -> CrossEncoderReranker:
    """One reranker (hence one loaded model) per configuration for the whole process."""
    if _OVERRIDE is not None:
        return _OVERRIDE
    key = (model_name, batch_size, timeout_seconds)
    with _INSTANCES_LOCK:
        if key not in _INSTANCES:
            _INSTANCES[key] = CrossEncoderReranker(model_name, batch_size, timeout_seconds)
        return _INSTANCES[key]


def override_reranker(reranker: CrossEncoderReranker | None) -> None:
    """Tests and the offline evaluation install a stand-in scorer here (None restores normal behaviour)."""
    global _OVERRIDE
    _OVERRIDE = reranker
