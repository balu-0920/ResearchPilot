"""Input validation shared by the routes and the agent tools (cheap, deterministic, no I/O).

Network-level URL safety (private addresses, redirects, ports) is enforced separately by `PageFetcher.check_url`;
`validate_public_url` is the *syntactic* first layer so obviously bad input never reaches it.
"""
import re
import unicodedata
from urllib.parse import urlsplit

from app.core.config import Settings
from app.core.exceptions import InvalidInputError

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")  # keeps \t \n \r
_URL_BAD_CHARS = re.compile(r"[\x00-\x20\x7f\\<>\"'`{}|^]")
_BLOCKED_HOST_SUFFIXES = (".local", ".localhost", ".internal", ".lan", ".home", ".corp", ".intranet")


def validate_question(text: str, settings: Settings) -> str:
    """Normalise and validate a user question; returns the cleaned text or raises InvalidInputError (422)."""
    if not isinstance(text, str):
        raise InvalidInputError("The question must be text.")
    cleaned = unicodedata.normalize("NFC", text).strip()
    if "\x00" in cleaned:
        raise InvalidInputError("The question contains invalid characters.")
    cleaned = _CONTROL.sub("", cleaned)
    if not cleaned:
        raise InvalidInputError("The question must not be blank.")
    if len(cleaned) > settings.max_question_length:
        raise InvalidInputError(f"The question is too long. The limit is {settings.max_question_length} characters.")
    return cleaned


def validate_public_url(url: str, settings: Settings) -> str:
    """Syntactic URL checks. Returns the URL or raises InvalidInputError. Only http(s), no credentials, no raw IPs-in-disguise."""
    if not isinstance(url, str) or not url.strip():
        raise InvalidInputError("The URL is empty.")
    url = url.strip()
    if len(url) > settings.max_url_length:
        raise InvalidInputError(f"The URL is too long. The limit is {settings.max_url_length} characters.")
    if _URL_BAD_CHARS.search(url):
        raise InvalidInputError("The URL contains invalid characters.")
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - raises ValueError for a malformed port
    except ValueError:
        raise InvalidInputError("The URL isn't valid.") from None
    if parts.scheme not in ("http", "https"):
        raise InvalidInputError("Only http and https URLs are allowed.")
    if not parts.hostname:
        raise InvalidInputError("The URL has no host.")
    if parts.username is not None or parts.password is not None:
        raise InvalidInputError("URLs with embedded credentials are not allowed.")
    host = parts.hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith(_BLOCKED_HOST_SUFFIXES) or "." not in host and ":" not in host:
        raise InvalidInputError("That address isn't a public website.")
    return url
