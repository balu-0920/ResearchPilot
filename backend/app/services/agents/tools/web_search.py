"""Web Search Tool: the existing Phase 4 search service. Returns results only; no page is fetched."""
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.core.exceptions import ServiceUnavailableError
from app.services.agents.tools.base import ToolContext, ToolOutput, clean_query, ToolInput

NAME = "web_search"
DESCRIPTION = (
    "Search the web for current or external information. Returns result titles, URLs, snippets and publication dates when "
    "available. Pages are not read until web_fetch is used."
)


class WebSearchInput(ToolInput):
    query: str = Field(..., min_length=1, max_length=400, description="The web search query.")


def build(ctx: ToolContext) -> StructuredTool:
    def run(query: str) -> dict:
        try:
            if not ctx.web_available:
                raise ServiceUnavailableError("Web search isn't configured on this server yet.")
            query = clean_query(query)
            if ctx.limiter is not None:
                ctx.limiter.check(str(ctx.user_id))  # every external search counts against the user's rate limit
            results = ctx.web_service.search(query, ctx.config.max_search_results)
        except Exception as exc:  # noqa: BLE001
            return ToolOutput.failure(NAME, exc, "The web search failed. Please try again.").model_dump()
        public = [r.public() for r in results]
        n = len(public)
        return ToolOutput(tool=NAME, summary=f"Found {n} web source{'s' if n != 1 else ''}", data={"results": public, "count": n}).model_dump()

    return StructuredTool.from_function(func=run, name=NAME, description=DESCRIPTION, args_schema=WebSearchInput)
