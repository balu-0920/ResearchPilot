"""Errors raised by the RAG services. Every `message` is safe to show to users."""
from app.core.exceptions import DomainError, ServiceUnavailableError, UpstreamError


class IngestionError(DomainError):
    """A document could not be processed (becomes status=FAILED with this message)."""


class EmptyDocumentError(IngestionError):
    pass


class EmbeddingError(ServiceUnavailableError):
    pass


class VectorSearchError(ServiceUnavailableError):
    pass


class LLMNotConfiguredError(ServiceUnavailableError):
    pass


class LLMError(UpstreamError):
    pass
