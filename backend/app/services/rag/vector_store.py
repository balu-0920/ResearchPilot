"""Step 6-7: store chunks in MongoDB and search them with Atlas Vector Search ($vectorSearch).

Everything vector-related that touches MongoDB lives here, so the retriever only depends on this
module's small interface.
"""
import logging
from typing import Any

from bson import ObjectId
from pymongo.database import Database
from pymongo.errors import PyMongoError
from pymongo.operations import SearchIndexModel

from app.core.config import Settings
from app.db.mongo import CHUNKS
from app.services.rag.errors import VectorSearchError

logger = logging.getLogger("researchpilot.vector_store")

INSERT_BATCH = 500


def vector_index_definition(settings: Settings) -> dict[str, Any]:
    """Atlas Vector Search index: 384-d cosine vectors, filterable by project_id."""
    return {
        "fields": [
            {
                "type": "vector",
                "path": "embedding",
                "numDimensions": settings.embedding_dimension,
                "similarity": "cosine",
            },
            # project_id MUST be a filter field so retrieval can be restricted to one project.
            {"type": "filter", "path": "project_id"},
        ]
    }


def ensure_vector_index(db: Database, settings: Settings) -> str:
    """Create the vector index if missing. Returns "exists" | "created" | "dimension_mismatch" | "unavailable".

    "dimension_mismatch": an index with this name exists but was built for another vector size (EMBEDDING_DIMENSION was changed).
    Vector search would fail or return nothing, so it is reported (readiness check, log) instead of silently used: drop and recreate
    the index and run `python -m scripts.reembed` (see README, "Changing the embedding model").

    "unavailable" means this MongoDB doesn't support Atlas Search (e.g. a plain `mongo` image); the
    rest of the app keeps working and RAG queries report that vector search isn't available.
    """
    name = settings.vector_index_name
    try:
        existing = list(db[CHUNKS].list_search_indexes(name))
        if existing:
            definition = existing[0].get("latestDefinition") or existing[0].get("definition") or {}
            dims = {f.get("numDimensions") for f in definition.get("fields", []) if f.get("type") == "vector"}
            if dims and dims != {settings.embedding_dimension}:
                logger.error("Vector index %r has numDimensions=%s but EMBEDDING_DIMENSION=%s: recreate the index and re-embed",
                             name, sorted(d for d in dims if d), settings.embedding_dimension)
                return "dimension_mismatch"
            return "exists"
        db[CHUNKS].create_search_index(
            SearchIndexModel(definition=vector_index_definition(settings), name=name, type="vectorSearch")
        )
        logger.info("Created vector search index %r (it may take a minute to become queryable)", name)
        return "created"
    except Exception as exc:  # OperationFailure on non-Atlas servers, or network errors
        logger.warning("Vector search index unavailable (%s). Use MongoDB Atlas or the Atlas local image.", type(exc).__name__)
        return "unavailable"


def insert_chunks(db: Database, chunks: list[dict]) -> None:
    for i in range(0, len(chunks), INSERT_BATCH):
        db[CHUNKS].insert_many(chunks[i : i + INSERT_BATCH])


def delete_document_chunks(db: Database, document_id: ObjectId) -> int:
    return db[CHUNKS].delete_many({"document_id": document_id}).deleted_count


def search(db: Database, settings: Settings, project_id: ObjectId, query_vector: list[float], top_k: int) -> list[dict]:
    """Top-k nearest chunks **within one project**. Embeddings are never returned."""
    num_candidates = min(10_000, max(top_k * 10, 100))
    pipeline = [
        {
            "$vectorSearch": {
                "index": settings.vector_index_name,
                "path": "embedding",
                "queryVector": query_vector,
                "numCandidates": num_candidates,
                "limit": top_k,
                "filter": {"project_id": project_id},
            }
        },
        {
            "$project": {
                "text": 1,
                "document_id": 1,
                "project_id": 1,
                "chunk_index": 1,
                "metadata": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    try:
        return list(db[CHUNKS].aggregate(pipeline))
    except PyMongoError as exc:
        logger.error("Vector search failed: %s", type(exc).__name__)
        raise VectorSearchError("Search is temporarily unavailable. Please try again shortly.") from None
