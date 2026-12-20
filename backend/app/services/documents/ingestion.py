"""Document ingestion: extract -> clean -> chunk -> embed -> store, with status tracking.

Runs as a background task after the upload request returns. Any failure becomes status=FAILED
with a short user-safe message; stack traces only go to the server log.
"""
import logging
from datetime import datetime, timezone

from bson import ObjectId
from pymongo.database import Database

from app.core.config import Settings
from app.db.mongo import CHUNKS, DOCUMENTS
from app.services.rag import vector_store
from app.services.rag.chunker import chunk_pages, document_title, embedding_input
from app.services.rag.document_loader import OcrOptions, extract_text
from app.services.rag.embeddings import Embedder
from app.services.retrieval.bm25 import CACHE as bm25_cache
from app.services.rag.errors import EmbeddingError, EmptyDocumentError, IngestionError

logger = logging.getLogger("researchpilot.ingestion")


def _set(db: Database, document_id: ObjectId, **fields) -> bool:
    fields["updated_at"] = datetime.now(timezone.utc)
    return db[DOCUMENTS].update_one({"_id": document_id}, {"$set": fields}).matched_count > 0


def process_document(db: Database, embedder: Embedder, settings: Settings, document_id: ObjectId, content: bytes, file_type: str) -> None:
    try:
        doc = db[DOCUMENTS].find_one({"_id": document_id})
        if doc is None:
            return  # deleted before processing started
        _set(db, document_id, status="PROCESSING", error=None)

        ocr = OcrOptions(settings.ocr_language, settings.ocr_dpi, settings.ocr_max_pages) if settings.ocr_enabled else None
        pages = extract_text(content, file_type, max_pdf_pages=settings.max_pdf_pages, ocr=ocr)
        chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap, strategy=settings.chunking_strategy, min_chars=settings.chunk_min_chars)
        if not chunks:
            raise EmptyDocumentError("No readable text was found in this document.")
        title = document_title(pages, doc["filename"])

        # The title and section trail are embedded with the passage; the stored (and cited) chunk text stays the clean passage.
        vectors = embedder.embed_documents([embedding_input(c, title) for c in chunks])
        if len(vectors) != len(chunks) or any(len(v) != settings.embedding_dimension for v in vectors):
            raise EmbeddingError("Couldn't generate embeddings for this document.")

        if db[DOCUMENTS].find_one({"_id": document_id}, {"_id": 1}) is None:
            return  # deleted while we were working; store nothing

        now = datetime.now(timezone.utc)
        vector_store.insert_chunks(
            db,
            [
                {
                    "document_id": document_id,
                    "project_id": doc["project_id"],  # every chunk carries its project
                    "chunk_index": c.index,
                    "text": c.text,
                    "embedding": v,
                    "metadata": {"filename": doc["filename"], "page": c.page, "section": c.section, "title": title},
                    # which model produced the vector: lets a model change be detected and the chunks re-embedded safely
                    "embedding_model": settings.embedding_model,
                    "embedding_dim": settings.embedding_dimension,
                    "chunking": settings.chunking_strategy,
                    "created_at": now,
                }
                for c, v in zip(chunks, vectors)
            ],
        )
        bm25_cache.invalidate(doc["project_id"])
        if not _set(db, document_id, status="READY", chunk_count=len(chunks), error=None):
            # The document was deleted between the check above and now: don't leave orphans.
            db[CHUNKS].delete_many({"document_id": document_id})
    except (IngestionError, EmbeddingError) as exc:  # includes EmptyDocumentError
        _fail(db, document_id, exc.message)
    except Exception:
        logger.exception("Unexpected failure while processing document %s", document_id)
        _fail(db, document_id, "Processing failed unexpectedly. Try again or upload a different file.")


def _fail(db: Database, document_id: ObjectId, message: str) -> None:
    try:
        db[CHUNKS].delete_many({"document_id": document_id})  # no partial documents
        _set(db, document_id, status="FAILED", error=message, chunk_count=0)
    except Exception:
        logger.exception("Could not record failure for document %s", document_id)
