"""Safe re-embedding: bring every stored chunk to the configured embedding model.

Changing EMBEDDING_MODEL (or its dimension) makes the stored vectors incompatible with new query vectors. Chunks record the model
that produced their vector (`embedding_model`, `embedding_dim`), so the stale ones can be found and re-embedded in place from their
stored text; nothing is re-uploaded and no document is lost. Chunks written before version tracking existed have no
`embedding_model`; they are treated as current only when their vector length matches the configured dimension.

Run with the backend stopped or at low traffic:  python -m scripts.reembed [--project <id>] [--all] [--dry-run]
If the DIMENSION changed, the Atlas vector index must be recreated with the new numDimensions first (see README), because a
vector index only accepts vectors of its declared size.
"""
import logging
from collections.abc import Callable

from bson import ObjectId
from pymongo.database import Database

from app.core.config import Settings
from app.db.mongo import CHUNKS
from app.services.rag.chunker import Chunk, embedding_input
from app.services.rag.embeddings import Embedder
from app.services.retrieval.bm25 import CACHE as bm25_cache

logger = logging.getLogger("researchpilot.reembed")


def stale_filter(settings: Settings, project_id: ObjectId | None = None, everything: bool = False) -> dict:
    q: dict = {} if everything else {"$or": [
        {"embedding_model": {"$ne": settings.embedding_model}},
        {"embedding_model": {"$exists": False}},
        {"embedding_dim": {"$ne": settings.embedding_dimension}},
    ]}
    if project_id is not None:
        q = {"$and": [q, {"project_id": project_id}]} if q else {"project_id": project_id}
    return q


def count_stale(db: Database, settings: Settings, project_id: ObjectId | None = None) -> int:
    n = 0
    for c in db[CHUNKS].find(stale_filter(settings, project_id), {"embedding": 1, "embedding_model": 1}):
        if "embedding_model" not in c and len(c.get("embedding") or []) == settings.embedding_dimension:
            continue  # legacy chunk with a matching vector size: assumed current
        n += 1
    return n


def reembed(db: Database, embedder: Embedder, settings: Settings, *, project_id: ObjectId | None = None, everything: bool = False,
            batch_size: int = 64, dry_run: bool = False, progress: Callable[[int], None] | None = None) -> dict:
    """Re-embed stale chunks in batches. Returns {"stale": n, "updated": m}."""
    todo = []
    for c in db[CHUNKS].find(stale_filter(settings, project_id, everything), {"text": 1, "metadata": 1, "chunk_index": 1, "embedding": 1, "embedding_model": 1}):
        if not everything and "embedding_model" not in c and len(c.get("embedding") or []) == settings.embedding_dimension:
            continue
        todo.append(c)
    result = {"stale": len(todo), "updated": 0}
    if dry_run:
        return result
    for i in range(0, len(todo), batch_size):
        batch = todo[i : i + batch_size]
        texts = []
        for c in batch:
            meta = c.get("metadata") or {}
            texts.append(embedding_input(Chunk(c.get("chunk_index", 0), c["text"], meta.get("page"), meta.get("section")), meta.get("title")))
        vectors = embedder.embed_documents(texts)
        if len(vectors) != len(batch) or any(len(v) != settings.embedding_dimension for v in vectors):
            raise RuntimeError("The embedding model returned vectors of an unexpected size; nothing further was changed.")
        for c, v in zip(batch, vectors):
            db[CHUNKS].update_one({"_id": c["_id"]}, {"$set": {"embedding": v, "embedding_model": settings.embedding_model, "embedding_dim": settings.embedding_dimension}})
        result["updated"] += len(batch)
        if progress:
            progress(result["updated"])
    bm25_cache.clear()
    logger.info("re-embedded chunks", extra=result)
    return result
