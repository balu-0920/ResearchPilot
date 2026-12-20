"""Step 5: text -> 384-dimensional vectors with BAAI/bge-small-en-v1.5 (via sentence-transformers).

`EmbeddingService` is created once at application start-up and shared; the model is never
reloaded per request. Vectors are L2-normalised so cosine similarity == dot product.
"""
import logging
import threading
from typing import Protocol

from app.services.rag.errors import EmbeddingError

logger = logging.getLogger("researchpilot.embeddings")


class Embedder(Protocol):
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class EmbeddingService:
    def __init__(self, model_name: str, dimension: int, query_prefix: str = "", batch_size: int = 32):
        self.model_name = model_name
        self.dimension = dimension
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()  # one encode at a time keeps CPU usage predictable

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the model (downloads it on first run). Idempotent."""
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.model_name)
            actual = model.get_sentence_embedding_dimension()
        except Exception as exc:
            logger.error("Could not load embedding model %r: %s", self.model_name, type(exc).__name__)
            raise EmbeddingError("The embedding model is not available.") from None
        if actual != self.dimension:
            raise EmbeddingError(
                f"Embedding model produces {actual}-dimensional vectors but EMBEDDING_DIMENSION={self.dimension}."
            )
        self._model = model
        logger.info("Embedding model %r loaded (%d dimensions)", self.model_name, actual)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            self.load()
        try:
            with self._lock:
                vectors = self._model.encode(  # type: ignore[union-attr]
                    texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
                )
        except Exception as exc:
            logger.error("Embedding generation failed: %s", type(exc).__name__)
            raise EmbeddingError("Couldn't generate embeddings.") from None
        return [[float(x) for x in v] for v in vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts) if texts else []

    def embed_query(self, query: str) -> list[float]:
        return self._encode([self.query_prefix + query])[0]
