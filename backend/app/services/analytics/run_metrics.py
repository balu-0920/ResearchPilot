"""Safe operational metrics of one research run, stored on its `research_runs` document and written to the structured log.

Only numbers, counts and status words: no hidden reasoning, no prompts, no document or page text.
"""
import logging
from datetime import datetime, timezone

from app.core import telemetry
from app.core.logging import log_event

logger = logging.getLogger("researchpilot.research")


def begin() -> tuple[telemetry.Telemetry, dict]:
    """The request's collector (or a new one outside a request) and a snapshot to measure this run against."""
    tele = telemetry.current() or telemetry.start()
    return tele, tele.snapshot()


def _delta(before: dict, after: dict) -> dict:
    return {k: round(after[k] - before[k], 1) if isinstance(after[k], float) else after[k] - before[k] for k in after}


def finish_fields(
    started: datetime, tele: telemetry.Telemetry, before: dict, *, status: str, sources: list[dict], iterations: int, tool_calls: int,
    error_kind: str | None = None,
) -> dict:
    """The fields to `$set` when a run ends (completed or failed)."""
    now = datetime.now(timezone.utc)
    used = _delta(before, tele.snapshot())
    fields = {
        "status": status,
        "completed_at": now,
        "duration_ms": max(0, int((now - started).total_seconds() * 1000)),
        "iterations": iterations,
        "tool_calls": tool_calls,
        "sources_count": len(sources),
        "document_sources": sum(1 for s in sources if s.get("type", "document") == "document"),
        "web_sources": sum(1 for s in sources if s.get("type") == "web"),
        "llm_calls": used["llm_calls"],
        "retrieval_ms": used["retrieval_ms"],
        "web_search_ms": used["web_search_ms"],
        "web_fetch_ms": used["web_fetch_ms"],
        "cache_hits": used["cache_hits"],
    }
    if error_kind:
        fields["error_kind"] = error_kind
    log_event(
        logger, "research_completed" if status == "completed" else "research_failed",
        logging.INFO if status == "completed" else logging.WARNING,
        **{k: v for k, v in fields.items() if k not in ("completed_at",)},
    )
    return fields
