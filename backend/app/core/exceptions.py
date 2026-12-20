class DomainError(Exception):
    """Base class for errors raised by the service layer."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class NotFoundError(DomainError):
    pass


class ConflictError(DomainError):
    pass


class AuthenticationError(DomainError):
    pass


class InvalidInputError(DomainError):  # 422
    pass


class PayloadTooLargeError(DomainError):  # 413
    pass


class UnsupportedMediaError(DomainError):  # 415
    pass


class ServiceUnavailableError(DomainError):  # 503 - a dependency (vector search, embeddings, LLM config) is unavailable
    pass


class UpstreamError(DomainError):  # 502 - an external service (LLM) failed
    pass


class RateLimitedError(DomainError):  # 429 - too many web-research requests
    def __init__(self, message: str, retry_after: int = 60):
        super().__init__(message)
        self.retry_after = retry_after
