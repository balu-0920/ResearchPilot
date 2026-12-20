import hashlib
from datetime import datetime, timedelta, timezone

from bson import ObjectId
from pymongo.database import Database

from app.core.config import Settings
from app.core.exceptions import ConflictError, NotFoundError, PayloadTooLargeError
from app.core.object_id import parse_object_id
from app.db.mongo import CHUNKS, DOCUMENTS
from app.services.projects import get_owned_project
from app.services.rag.document_loader import detect_file_type, sanitize_filename
from app.services.retrieval.bm25 import CACHE as bm25_cache

# A document that hasn't progressed in this long was interrupted (e.g. the server restarted mid-way).
STALE_AFTER = timedelta(minutes=15)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def serialize_document(doc: dict) -> dict:
    return {
        "id": str(doc["_id"]),
        "project_id": str(doc["project_id"]),
        "filename": doc["filename"],
        "file_type": doc["file_type"],
        "file_size": doc["file_size"],
        "status": doc["status"],
        "chunk_count": doc.get("chunk_count", 0),
        "error": doc.get("error"),
        "created_at": doc["created_at"],
        "updated_at": doc["updated_at"],
    }


def _expire_stale(db: Database, query: dict) -> None:
    db[DOCUMENTS].update_many(
        {**query, "status": {"$in": ["UPLOADED", "PROCESSING"]}, "updated_at": {"$lt": _now() - STALE_AFTER}},
        {"$set": {"status": "FAILED", "error": "Processing was interrupted. Please upload the document again.", "updated_at": _now()}},
    )


def create_upload(
    db: Database, user_id: ObjectId, project_id: str, filename: str | None, content: bytes, settings: Settings, content_type: str | None = None
) -> dict:
    """Validate an upload and create its document record (status UPLOADED).

    Ownership is checked first; then size, filename, extension, declared MIME type, emptiness and content signature.
    The file is only ever held in memory (never written to disk under a user-chosen name, never executed).
    """
    project = get_owned_project(db, user_id, project_id)
    if len(content) > settings.max_upload_bytes:
        raise PayloadTooLargeError(f"The file is too large. The limit is {settings.max_upload_mb} MB.")
    safe_name = sanitize_filename(filename)
    file_type = detect_file_type(safe_name, content, content_type)  # raises on unsupported/empty/mismatched files
    content_hash = hashlib.sha256(content).hexdigest()
    if settings.duplicate_document_policy == "reject":
        same = db[DOCUMENTS].find_one(
            {"project_id": project["_id"], "content_hash": content_hash, "status": {"$in": ["UPLOADED", "PROCESSING", "READY"]}},
            {"filename": 1},
        )
        if same is not None:  # exactly the same bytes already in this project (other projects are unaffected)
            raise ConflictError(f"This file is already in the project as \"{same['filename']}\".")
    now = _now()
    doc = {
        "project_id": project["_id"],
        "filename": safe_name,
        "file_type": file_type,
        "file_size": len(content),
        "content_hash": content_hash,
        "status": "UPLOADED",
        "chunk_count": 0,
        "error": None,
        "created_at": now,
        "updated_at": now,
    }
    doc["_id"] = db[DOCUMENTS].insert_one(doc).inserted_id
    return doc


def get_owned_document(db: Database, user_id: ObjectId, document_id: str) -> dict:
    """Fetch a document only if its project belongs to the user (others' look like 404)."""
    oid = parse_object_id(document_id, "Document")
    _expire_stale(db, {"_id": oid})
    doc = db[DOCUMENTS].find_one({"_id": oid})
    if doc is None:
        raise NotFoundError("Document not found")
    try:
        get_owned_project(db, user_id, str(doc["project_id"]))
    except NotFoundError:
        raise NotFoundError("Document not found") from None
    return doc


def list_documents(db: Database, user_id: ObjectId, project_id: str) -> list[dict]:
    project = get_owned_project(db, user_id, project_id)
    _expire_stale(db, {"project_id": project["_id"]})
    return list(db[DOCUMENTS].find({"project_id": project["_id"]}).sort("created_at", -1))


def delete_document(db: Database, user_id: ObjectId, document_id: str) -> None:
    """Delete the document and ALL of its chunks so it can never be retrieved again."""
    doc = get_owned_document(db, user_id, document_id)
    db[CHUNKS].delete_many({"document_id": doc["_id"]})
    db[DOCUMENTS].delete_one({"_id": doc["_id"]})
    bm25_cache.invalidate(doc["project_id"])
