"""Document Search Tool: the current project's uploaded documents, via the existing MongoDB Atlas Vector Search."""
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.services.agents.tools.base import ToolContext, ToolOutput, clean_query, ToolInput
from app.services.graph.utils import document_to_evidence
from app.services.rag.retriever import MongoVectorRetriever

NAME = "document_search"
DESCRIPTION = (
    "Search the uploaded documents of the CURRENT research project (semantic search). Use for questions about the user's own "
    "files. Returns relevant passages with filename, page and similarity score."
)


class DocumentSearchInput(ToolInput):
    query: str = Field(..., min_length=1, max_length=400, description="What to look for, phrased as a search query.")


def build(ctx: ToolContext) -> StructuredTool:
    def run(query: str) -> dict:
        try:
            ctx.authorize()
            query = clean_query(query)
            retriever = MongoVectorRetriever(db=ctx.db, embedder=ctx.embedder, settings=ctx.settings, project_id=ctx.project_id, top_k=ctx.config.document_top_k)
            evidence = [document_to_evidence(d) for d in retriever.invoke(query)]
        except Exception as exc:  # noqa: BLE001 - mapped to a user-safe failure below
            return ToolOutput.failure(NAME, exc, "Searching your documents failed. Please try again.").model_dump()
        n = len(evidence)
        return ToolOutput(tool=NAME, summary=f"Retrieved {n} relevant document chunk{'s' if n != 1 else ''}", data={"evidence": evidence, "count": n}).model_dump()

    return StructuredTool.from_function(func=run, name=NAME, description=DESCRIPTION, args_schema=DocumentSearchInput)
