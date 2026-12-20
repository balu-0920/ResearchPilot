"""MongoDB connection and index management (PyMongo, Atlas compatible)."""
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database

from app.core.config import Settings

USERS = "users"
PROJECTS = "research_projects"
SESSIONS = "research_sessions"
MESSAGES = "messages"
DOCUMENTS = "documents"
CHUNKS = "document_chunks"
RESEARCH_RUNS = "research_runs"


def create_client(settings: Settings) -> MongoClient:
    # tz_aware so datetimes round-trip as UTC-aware values.
    return MongoClient(settings.mongodb_uri, tz_aware=True, serverSelectionTimeoutMS=5000)


# Every index below exists because of a query the code really makes (file:function in the last column).
# (collection, index name, keys, options, why)
INDEX_PLAN: list[tuple[str, str, list[tuple[str, int]], dict, str]] = [
    (USERS, "uniq_email", [("email", ASCENDING)], {"unique": True}, "login / register lookup by email (auth/service.py), uniqueness"),
    (PROJECTS, "user_updated", [("user_id", ASCENDING), ("updated_at", DESCENDING)], {}, "project list per user; ownership check filters on user_id"),
    (SESSIONS, "project_updated", [("project_id", ASCENDING), ("updated_at", DESCENDING)], {}, "session list per project (sessions/service.py)"),
    (MESSAGES, "session_created_id", [("session_id", ASCENDING), ("created_at", ASCENDING), ("_id", ASCENDING)], {},
     "message list and chat history: filter by session, sort by created_at then _id (fully index-sorted)"),
    (DOCUMENTS, "project_created", [("project_id", ASCENDING), ("created_at", DESCENDING)], {}, "document list per project"),
    (DOCUMENTS, "project_status", [("project_id", ASCENDING), ("status", ASCENDING)], {},
     "count of READY documents before every research run; stale-document sweep (documents/service.py)"),
    (DOCUMENTS, "project_content_hash", [("project_id", ASCENDING), ("content_hash", ASCENDING)], {},
     "duplicate-upload check (same file content already in the project)"),
    (CHUNKS, "document_chunk", [("document_id", ASCENDING), ("chunk_index", ASCENDING)], {}, "delete / rebuild the chunks of one document"),
    (CHUNKS, "chunk_project", [("project_id", ASCENDING)], {}, "delete a project's chunks. (Vector search itself uses the Atlas vector index, filtered on project_id)"),
    (RESEARCH_RUNS, "session_created", [("session_id", ASCENDING), ("created_at", DESCENDING)], {}, "runs of one session"),
    (RESEARCH_RUNS, "project_created", [("project_id", ASCENDING), ("created_at", DESCENDING)], {},
     "project analytics (match on project_id) and project deletion"),
]
# Indexes created by earlier phases that the plan above supersedes (dropped if present, so writes don't pay for them).
OBSOLETE_INDEXES: list[tuple[str, str]] = [(MESSAGES, "session_created"), (RESEARCH_RUNS, "run_project")]


def ensure_indexes(db: Database) -> None:
    """Create the planned indexes (idempotent) and drop superseded ones. Safe to run at every start-up."""
    for collection, name in OBSOLETE_INDEXES:
        try:
            db[collection].drop_index(name)
        except Exception:  # noqa: BLE001 - not present (the normal case on a fresh database)
            pass
    for collection, name, keys, options, _why in INDEX_PLAN:
        db[collection].create_index(keys, name=name, **options)
