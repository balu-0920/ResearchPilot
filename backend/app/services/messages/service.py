from datetime import datetime, timezone

from bson import ObjectId
from pymongo.database import Database

from app.db.mongo import MESSAGES
from app.models.documents import MessageRole
from app.services.projects import touch_project
from app.services.sessions import get_owned_session, touch_session


def serialize_message(doc: dict) -> dict:
    return {
        "id": str(doc["_id"]),
        "session_id": str(doc["session_id"]),
        "role": doc["role"],
        "content": doc["content"],
        "created_at": doc["created_at"],
        "sources": doc.get("sources", []),
        "research_trace": doc.get("research_trace", []),
        "research_stats": doc.get("research_stats"),
    }


def list_messages(db: Database, user_id: ObjectId, session_id: str) -> list[dict]:
    session = get_owned_session(db, user_id, session_id)
    return list(db[MESSAGES].find({"session_id": session["_id"]}).sort([("created_at", 1), ("_id", 1)]))


def add_message(
    db: Database,
    user_id: ObjectId,
    session_id: str,
    content: str,
    role: MessageRole = "user",
    sources: list[dict] | None = None,
    research_trace: list[dict] | None = None,
    research_stats: dict | None = None,
) -> dict:
    """Store a message.

    User messages come from the chat endpoint; assistant messages (with their citation
    `sources`) are stored by the RAG chat flow.
    """
    session = get_owned_session(db, user_id, session_id)
    doc = {
        "session_id": session["_id"],
        "role": role,
        "content": content,
        "created_at": datetime.now(timezone.utc),
    }
    if sources:
        doc["sources"] = sources
    if research_trace:
        doc["research_trace"] = research_trace  # high-level steps only, never reasoning
    if research_stats:
        doc["research_stats"] = research_stats  # counts and duration only
    doc["_id"] = db[MESSAGES].insert_one(doc).inserted_id
    touch_session(db, session["_id"])
    touch_project(db, session["project_id"])
    return doc
