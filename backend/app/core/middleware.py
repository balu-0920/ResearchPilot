"""Request middleware (pure ASGI, so streaming responses are untouched): request id, timing, security headers, access log,
and a last-resort handler that turns an unexpected exception into a generic 500 without leaking details."""
import json
import logging
import re
import time
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core import telemetry
from app.core.logging import bind, get_context, log_event, reset_context

logger = logging.getLogger("researchpilot.access")
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")  # never echo arbitrary client input into headers/logs

SECURITY_HEADERS = [
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cache-control", b"no-store"),  # API responses can contain private research results
]


class RequestContextMiddleware:
    """See the module docstring. Also rejects requests whose DECLARED Content-Length is over the limit before the body is read
    (uploads: MAX_DOCUMENT_SIZE_MB + multipart overhead; everything else: 256 KB). A chunked request without a length is still
    bounded by the handlers' own limits."""

    def __init__(self, app: ASGIApp, max_upload_bytes: int = 10 * 1024 * 1024, max_json_bytes: int = 256 * 1024):
        self.app = app
        self.max_upload_bytes = max_upload_bytes
        self.max_json_bytes = max_json_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = dict(scope.get("headers") or []).get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if _VALID_REQUEST_ID.match(incoming) else uuid.uuid4().hex
        reset_context()
        bind(request_id=request_id)
        stats = telemetry.start()
        started = time.perf_counter()
        status = 500
        started_response = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status, started_response
            if message["type"] == "http.response.start":
                started_response = True
                status = message["status"]
                present = {k.lower() for k, _ in message.get("headers", [])}
                headers = list(message.get("headers", [])) + [(b"x-request-id", request_id.encode())]
                headers += [(k, v) for k, v in SECURITY_HEADERS if k not in present]
                message = {**message, "headers": headers}
            await send(message)

        try:
            if scope["method"] in ("POST", "PUT") and self._too_large(scope):
                status = 413
                body = json.dumps({"detail": "The request is too large."}).encode()
                await send_wrapper({"type": "http.response.start", "status": 413, "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
                await send_wrapper({"type": "http.response.body", "body": body})
                return
            await self.app(scope, receive, send_wrapper)
        except Exception:  # noqa: BLE001 - last resort: log (redacted) with a traceback, answer generically
            logger.exception("unhandled_exception")
            if not started_response:
                status = 500
                body = json.dumps({"detail": "Something went wrong on our side. Please try again.", "request_id": request_id}).encode()
                await send_wrapper({"type": "http.response.start", "status": 500, "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
                await send_wrapper({"type": "http.response.body", "body": body})
        finally:
            path = scope.get("path", "")
            level = logging.DEBUG if path in ("/health", "/health/ready", "/api/health") else (logging.ERROR if status >= 500 else logging.INFO)
            log_event(
                logger, "request", level, method=scope.get("method"), path=path, status=status,
                duration_ms=round((time.perf_counter() - started) * 1000, 1), **stats.snapshot(),
            )

    def _too_large(self, scope: Scope) -> bool:
        raw = dict(scope.get("headers") or []).get(b"content-length")
        if raw is None or not raw.isdigit():
            return False
        limit = self.max_upload_bytes + 64 * 1024 if scope.get("path", "").endswith("/documents/upload") else self.max_json_bytes
        return int(raw) > limit
