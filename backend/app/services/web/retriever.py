"""The web as a LangChain retriever, so it plugs into the same chains as the document retriever."""
from typing import Any, Callable

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field

from app.services.web.service import WebResearchService


class WebSearchRetriever(BaseRetriever):
    """query -> web search -> read pages -> Documents (metadata.source_type == "web").

    Per-request object: `warnings` collects anything worth telling the user (pages that couldn't be read),
    `on_stage` lets the caller report progress ("reading_sources").
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    service: Any
    on_stage: Callable[[str], None] | None = None
    warnings: list[str] = Field(default_factory=list)

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        service: WebResearchService = self.service
        results = service.search(query)
        if not results:
            return []
        if self.on_stage:
            self.on_stage("reading_sources")
        research = service.read(results)
        self.warnings.extend(research.warnings)
        return research.documents
