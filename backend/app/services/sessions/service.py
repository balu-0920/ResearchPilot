from datetime import datetime, timezone

from bson import ObjectId
from pymongo.database import Database

from app.core.logging import bind as bind_log_context
from app.core.exceptions import NotFoundError
from app.core.object_id import parse_object_id
from app.db.mongo import SESSIONS
from app.schemas.sessions import SessionCreate
from app.services.projects import get_owned_project, touch_project


def serialize_session(doc: dict) -> dict:
    return {
        "id": str(doc["_id"]),
        "project_id": str(doc["project_id"]),
        "title": doc["title"],
        "created_at": doc["created_at"],
        "updated_at": doc["updated_at"],
    }


def list_sessions(db: Database, user_id: ObjectId, project_id: str) -> list[dict]:
    project = get_owned_project(db, user_id, project_id)
    return list(db[SESSIONS].find({"project_id": project["_id"]}).sort("updated_at", -1))


def create_session(db: Database, user_id: ObjectId, project_id: str, data: SessionCreate) -> dict:
    project = get_owned_project(db, user_id, project_id)
    now = datetime.now(timezone.utc)
    doc = {"project_id": project["_id"], "title": data.title, "created_at": now, "updated_at": now}
    doc["_id"] = db[SESSIONS].insert_one(doc).inserted_id
    touch_project(db, project["_id"])
    return doc


def get_owned_session(db: Database, user_id: ObjectId, session_id: str) -> dict:
    """Fetch a session only if its parent project belongs to the user."""
    session = db[SESSIONS].find_one({"_id": parse_object_id(session_id, "Session")})
    if session is None:
        raise NotFoundError("Session not found")
    try:
        get_owned_project(db, user_id, str(session["project_id"]))
    except NotFoundError:
        raise NotFoundError("Session not found") from None
    bind_log_context(session_id=session["_id"])
    return session


def touch_session(db: Database, session_id: ObjectId) -> None:
    db[SESSIONS].update_one({"_id": session_id}, {"$set": {"updated_at": datetime.now(timezone.utc)}})
