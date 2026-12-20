"""Web Page Fetch Tool: reads selected pages through the existing safe fetcher and parser (Phase 4).

Only URLs that a web_search of this run returned can be fetched, so the model can neither invent a URL nor point the
fetcher at an arbitrary address. The fetcher itself still blocks private networks, redirects to them and oversized pages.
"""
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.core.exceptions import InvalidInputError, ServiceUnavailableError
from app.services.agents.tools.base import ToolContext, ToolOutput, ToolInput
from app.services.graph.utils import document_to_evidence
from app.services.guardrails import validate_public_url
from app.services.web.models import WebResult

NAME = "web_fetch"
DESCRIPTION = (
    "Fetch and read selected web pages (URLs must come from a previous web_search result). Returns cleaned page text with "
    "title, URL and metadata. Falls back to the search snippet for a page that can't be read."
)


class WebFetchInput(ToolInput):
    urls: list[str] = Field(..., min_length=1, max_length=5, description="URLs copied exactly from earlier search results.")


def build(ctx: ToolContext) -> StructuredTool:
    def run(urls: list[str]) -> dict:
        try:
            if not ctx.web_available:
                raise ServiceUnavailableError("Web search isn't configured on this server yet.")
            chosen, seen = [], set()
            for u in urls:
                u = validate_public_url(u, ctx.settings)  # length, scheme, credentials, localhost-style hosts
                if u in seen:
                    continue
                seen.add(u)
                if u not in ctx.candidates:
                    raise InvalidInputError("Only URLs returned by a web search can be fetched.")
                c = ctx.candidates[u]
                chosen.append(WebResult(title=c.get("title") or u, url=u, snippet=c.get("snippet") or "", source=c.get("source") or "", published_date=c.get("published_date")))
            if not chosen:
                raise InvalidInputError("No URL to fetch.")
            research = ctx.web_service.read(chosen)
        except Exception as exc:  # noqa: BLE001
            return ToolOutput.failure(NAME, exc, "Reading the web pages failed. Please try again.").model_dump()
        evidence = [document_to_evidence(d) for d in research.documents]
        summary = f"Fetched {research.pages_read} web page{'s' if research.pages_read != 1 else ''}"
        if research.pages_failed:
            summary += f" ({research.pages_failed} couldn't be read)"
        data = {"evidence": evidence, "pages_read": research.pages_read, "pages_failed": research.pages_failed, "warnings": research.warnings, "urls": [r.url for r in chosen]}
        return ToolOutput(tool=NAME, summary=summary, data=data).model_dump()

    return StructuredTool.from_function(func=run, name=NAME, description=DESCRIPTION, args_schema=WebFetchInput)
