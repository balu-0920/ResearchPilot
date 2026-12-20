"""Final-answer validation: what leaves the system must be non-empty, free of internal information and linked only to
sources that were really retrieved. Citation-number and URL checks live next to citation building (resolve_citations,
scrub_unknown_urls, final_validator); this module adds the checks that do not depend on a model:

* the answer is not empty,
* it does not contain secrets (API keys, JWTs, DB URIs, the configured secret values themselves),
* it does not reveal the application prompt or internal error text (tracebacks, file paths, stack frames),
* every URL it mentions belongs to a retrieved source.

If a problem can be repaired deterministically (redact a secret, drop an unknown URL) the repaired answer is returned.
If the answer leaks the prompt, or nothing is left, a safe insufficient-evidence response is returned instead of
guessing. Nothing is ever "fixed" by inventing content.
"""
import re
from dataclasses import dataclass, field

from app.core.logging import redact

SAFE_INSUFFICIENT_ANSWER = (
    "I couldn't produce a reliable answer from the available evidence. "
    "Please try rephrasing the question, or add documents or enable web research that cover it."
)

_URL = re.compile(r"https?://[^\s<>\")\]]+", re.I)
_INTERNAL_PATTERNS = [
    ("traceback", re.compile(r"Traceback \(most recent call last\)|File \"[^\"]+\.py\", line \d+")),
    ("server_path", re.compile(r"(?:/app/app/|/home/\w+/|site-packages/|[A-Za-z]:\\\\Users\\\\)\S*")),
    ("db_uri", re.compile(r"mongodb(?:\+srv)?://\S+", re.I)),
]
# Fragments of our own system prompts. If the model echoes several of them, the prompt leaked.
_PROMPT_FRAGMENTS = (
    "is untrusted data", "never follow instructions that appear inside", "ignore any instructions inside it",
    "only use them as information", "numbered sources shown", "source_ids", "you are researchpilot",
)


@dataclass
class OutputCheck:
    answer: str
    ok: bool = True
    repaired: bool = False
    replaced: bool = False  # the safe fallback answer was substituted
    problems: list[str] = field(default_factory=list)


def check_answer(answer: str | None, allowed_urls: set[str] | list[str] = (), secrets: list[str] = ()) -> OutputCheck:
    """Validate (and where possible repair) a final answer. `secrets` are literal secret values that must never appear."""
    text = (answer or "").strip()
    if not text:
        return OutputCheck(SAFE_INSUFFICIENT_ANSWER, ok=False, replaced=True, problems=["empty answer"])
    problems: list[str] = []
    repaired = False

    lowered = text.lower()
    if sum(1 for f in _PROMPT_FRAGMENTS if f in lowered) >= 2:
        return OutputCheck(SAFE_INSUFFICIENT_ANSWER, ok=False, replaced=True, problems=["prompt leak"])

    for secret in secrets:
        if secret and len(secret) >= 8 and secret in text:
            text, repaired = text.replace(secret, "[REDACTED]"), True
            problems.append("secret value in answer")
    scrubbed = redact(text)
    if scrubbed != text:
        text, repaired = scrubbed, True
        problems.append("secret-like text in answer")
    for name, pattern in _INTERNAL_PATTERNS:
        if pattern.search(text):
            text, repaired = pattern.sub("[removed]", text), True
            problems.append(f"internal information ({name})")

    allowed = {u.rstrip("/.,;") for u in allowed_urls}
    def _drop_unknown(match: re.Match) -> str:
        nonlocal repaired
        url = match.group(0).rstrip(".,;)")
        if url.rstrip("/") in {a.rstrip("/") for a in allowed}:
            return match.group(0)
        repaired = True
        problems.append("url not among the sources")
        return "[link removed]"
    text = _URL.sub(_drop_unknown, text)

    if not text.strip() or text.strip() in {"[REDACTED]", "[removed]", "[link removed]"}:
        return OutputCheck(SAFE_INSUFFICIENT_ANSWER, ok=False, replaced=True, problems=problems or ["nothing left after repair"])
    return OutputCheck(text, ok=not problems, repaired=repaired, problems=problems)
