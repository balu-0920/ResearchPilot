"""Smoke test of the REAL stack: MongoDB Atlas (or the Atlas-local container) + the real embedding model.

The unit/API tests use an in-memory MongoDB fake and a fake embedder, so they cannot prove that
$vectorSearch and bge-small work. Run this once against your real database:

    cd backend
    pip install -r requirements.txt
    MONGODB_URI="mongodb+srv://..." MONGODB_DATABASE=researchpilot_smoke JWT_SECRET=$(openssl rand -hex 32) \\
        python -m scripts.atlas_smoke_test

It uses a throwaway project id, ingests the four sample documents, waits for the vector index to
become queryable, checks relevance and project isolation, and then deletes everything it created.
No LLM is called. Exit code 0 means every check passed.
"""
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from bson import ObjectId

from app.core.config import get_settings
from app.db.mongo import CHUNKS, DOCUMENTS, create_client, ensure_indexes
from app.services.documents.ingestion import process_document
from app.services.rag.embeddings import EmbeddingService
from app.services.rag.retrieval import retrieve_chunks as retrieve
from app.services.rag.vector_store import ensure_vector_index

SAMPLES = Path(__file__).resolve().parent.parent / "sample_data"
EXPECT = [
    ("How does retrieval augmented generation reduce hallucination?", "retrieval_augmented_generation.txt"),
    ("What is an agent that plans, uses tools and reflects?", "agentic_ai.txt"),
    ("What is a transformer context window?", "large_language_models.txt"),
    ("When was the Dartmouth workshop on artificial intelligence?", "artificial_intelligence.txt"),
]


def check(ok: bool, label: str) -> None:
    print(("PASS " if ok else "FAIL ") + label)
    if not ok:
        raise SystemExit(1)


def main() -> None:
    settings = get_settings()
    client = create_client(settings)
    db = client[settings.mongodb_database]
    client.admin.command("ping")
    check(True, "connected to MongoDB")

    ensure_indexes(db)
    status = ensure_vector_index(db, settings)
    check(status in {"exists", "created"}, f"vector index present (status: {status})")

    embedder = EmbeddingService(settings.embedding_model, settings.embedding_dimension, settings.embedding_query_prefix)
    embedder.load()
    check(embedder.loaded and len(embedder.embed_query("hello")) == 384, "embedding model loaded, 384 dimensions")

    project_a, project_b = ObjectId(), ObjectId()
    doc_ids: list[ObjectId] = []
    try:
        for path in sorted(SAMPLES.glob("*.txt")):
            now = datetime.now(timezone.utc)
            doc = {"project_id": project_a, "filename": path.name, "file_type": "txt", "file_size": path.stat().st_size,
                   "status": "UPLOADED", "chunk_count": 0, "error": None, "created_at": now, "updated_at": now}
            doc_id = db[DOCUMENTS].insert_one(doc).inserted_id
            doc_ids.append(doc_id)
            process_document(db, embedder, settings, doc_id, path.read_bytes(), "txt")
            stored = db[DOCUMENTS].find_one({"_id": doc_id})
            check(stored["status"] == "READY" and stored["chunk_count"] > 0, f"ingested {path.name} ({stored['chunk_count']} chunks)")

        print("waiting for the vector index to become queryable (can take a minute on a new index)...")
        deadline = time.time() + 180
        results = []
        while time.time() < deadline:
            try:
                results = retrieve(db, embedder, settings, project_a, EXPECT[0][0])
            except Exception:
                results = []
            if results:
                break
            time.sleep(5)
        check(bool(results), "vector search returns results")

        for question, expected in EXPECT:
            top = retrieve(db, embedder, settings, project_a, question)
            check(bool(top) and top[0].filename == expected, f"top result for {question!r} is {expected} (got {top[0].filename if top else None})")
            check(all(0.0 <= r.score <= 1.0 for r in top), "scores are within [0, 1]")

        check(retrieve(db, embedder, settings, project_b, EXPECT[0][0]) == [], "project B (no documents) retrieves nothing from project A")
    finally:
        db[CHUNKS].delete_many({"document_id": {"$in": doc_ids}})
        db[DOCUMENTS].delete_many({"_id": {"$in": doc_ids}})
        client.close()
        print("cleaned up")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    sys.exit(main())
