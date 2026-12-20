"""A LangChain retriever on top of the existing MongoDB Atlas Vector Search.

LangChain is not the search engine here: `retrieval.retrieve_chunks` still runs `$vectorSearch`
(filtered by project_id). This class only exposes it through LangChain's `BaseRetriever` interface and
returns LangChain `Document`s, so it can be dropped into a Runnable chain.

    LangChain chain -> MongoVectorRetriever -> retrieve_chunks -> $vectorSearch (project filter) -> chunks
"""
from typing import Any

from bson import ObjectId
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from app.core.config import Settings
from app.services.rag.retrieval import RetrievedChunk, retrieve_chunks


def chunk_to_document(chunk: RetrievedChunk) -> Document:
    """A retrieved chunk as a LangChain Document. The metadata is what citations are built from."""
    return Document(
        page_content=chunk.text,
        metadata={
            "document_id": chunk.document_id,
            "project_id": chunk.project_id,
            "filename": chunk.filename,
            "page": chunk.page,
            "chunk_id": chunk.chunk_id,
            "chunk_index": chunk.chunk_index,
            "score": chunk.score,
            "section": chunk.section,
            "title": chunk.title,
        },
    )


class MongoVectorRetriever(BaseRetriever):
    """Retrieves the chunks of ONE project. The project is fixed at construction time, so a chain built for
    project A has no way to ask for project B's chunks. The caller must already have verified ownership."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    db: Any
    embedder: Any
    settings: Settings
    project_id: ObjectId
    top_k: int | None = None  # default: settings.top_k

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        chunks = retrieve_chunks(self.db, self.embedder, self.settings, self.project_id, query, self.top_k)
        return [chunk_to_document(c) for c in chunks]
