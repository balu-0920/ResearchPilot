"""Structured logging: one JSON object per line (or readable text in development), request-scoped context, redaction.

Every log line made while a request is being handled automatically carries `request_id`, and (once known) `user_id`,
`project_id` and `session_id`. Secrets are never logged: a filter masks anything that looks like a bearer token, a JWT or an
API key, and call sites only pass identifiers and numbers (never document text, questions' contents or model reasoning).
"""
import contextvars
import json
import logging
import re
import sys
from datetime import datetime, timezone

_CONTEXT_FIELDS = ("request_id", "user_id", "project_id", "session_id")
# The dict is mutated IN PLACE: sync route handlers run in a worker thread with a *copy* of the context, but the copy
# still points at the same dict, so ids bound there (user, project, session) are visible to the access-log middleware.
_context: contextvars.ContextVar[dict | None] = contextvars.ContextVar("log_context", default=None)

# Patterns that must never appear in a log line.
_REDACTIONS = [
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer [REDACTED]"),
    (re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}"), "[REDACTED_JWT]"),
    (re.compile(r"\b(sk|tvly|pk|rk)[-_][A-Za-z0-9_-]{12,}"), "[REDACTED_KEY]"),
    (re.compile(r"(?i)\b(api[_-]?key|secret|password|token|authorization)(\"?\s*[:=]\s*\"?)[^\s\",;}]{4,}"), r"\1\2[REDACTED]"),
    (re.compile(r"(?i)(mongodb(?:\+srv)?://[^:/@\s]+:)[^@\s]+@"), r"\1[REDACTED]@"),
]


def redact(text: str) -> str:
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


def bind(**fields) -> None:
    """Add request-scoped context (only the known identifier fields; None values are ignored)."""
    current = _context.get()
    if current is None:
        current = {}
        _context.set(current)
    current.update({k: str(v) for k, v in fields.items() if k in _CONTEXT_FIELDS and v is not None})


def get_context() -> dict:
    return dict(_context.get() or {})


def reset_context() -> dict:
    """Start a fresh context for a new request and return it."""
    fresh: dict = {}
    _context.set(fresh)
    return fresh


class _ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        for key, value in (_context.get() or {}).items():
            if not hasattr(record, key):
                setattr(record, key, value)
        return True


class _RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 - a malformed log call must not break the request
            message = str(record.msg)
        record.msg, record.args = redact(message), None
        if record.exc_info and not record.exc_text:
            record.exc_text = redact(logging.Formatter().formatException(record.exc_info))
        return True


# Attributes of a plain LogRecord; anything else passed via `extra=` is a structured field.
_STANDARD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _STANDARD and not key.startswith("_"):
                payload[key] = value if isinstance(value, (str, int, float, bool, type(None), list, dict)) else str(value)
        if record.exc_info:
            payload["exception"] = record.exc_text or redact(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = f"{self.formatTime(record, '%H:%M:%S')} {record.levelname:<7} {record.name}: {record.getMessage()}"
        extras = [f"{k}={v}" for k, v in vars(record).items() if k not in _STANDARD and not k.startswith("_")]
        if extras:
            base += "  " + " ".join(extras)
        if record.exc_info:
            base += "\n" + (record.exc_text or redact(self.formatException(record.exc_info)))
        return base


def configure_logging(level: str = "INFO", fmt: str = "text") -> None:
    """Install one handler on the root logger. Safe to call repeatedly (it replaces its own handler)."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_researchpilot", False):
            root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    handler._researchpilot = True  # type: ignore[attr-defined]
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    handler.addFilter(_ContextFilter())
    handler.addFilter(_RedactingFilter())
    root.addHandler(handler)
    root.setLevel(level)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # request URLs of search calls can carry query text
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").disabled = True  # replaced by the structured access log in the middleware


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields) -> None:
    """A structured event: `event` is the message, `fields` are safe operational values (ids, counts, durations)."""
    logger.log(level, event, extra={k: v for k, v in fields.items() if v is not None})
