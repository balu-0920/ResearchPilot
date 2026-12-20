from datetime import datetime, timezone

from bson import ObjectId
from pymongo.database import Database

from app.core.logging import bind as bind_log_context
from app.core.exceptions import NotFoundError
from app.core.object_id import parse_object_id
from app.db.mongo import CHUNKS, DOCUMENTS, MESSAGES, PROJECTS, RESEARCH_RUNS, SESSIONS
from app.schemas.projects import ProjectCreate, ProjectUpdate


def _now() -> datetime:
    return datetime.now(timezone.utc)


def serialize_project(doc: dict) -> dict:
    return {
        "id": str(doc["_id"]),
        "title": doc["title"],
        "description": doc.get("description", ""),
        "created_at": doc["created_at"],
        "updated_at": doc["updated_at"],
    }


def get_owned_project(db: Database, user_id: ObjectId, project_id: str) -> dict:
    """Fetch a project only if it belongs to the user. Others' projects look like 404."""
    doc = db[PROJECTS].find_one({"_id": parse_object_id(project_id, "Project"), "user_id": user_id})
    if doc is None:
        raise NotFoundError("Project not found")
    bind_log_context(project_id=doc["_id"])  # log lines of this request now carry the (verified) project
    return doc


def list_projects(db: Database, user_id: ObjectId) -> list[dict]:
    return list(db[PROJECTS].find({"user_id": user_id}).sort("updated_at", -1))


def create_project(db: Database, user_id: ObjectId, data: ProjectCreate) -> dict:
    now = _now()
    doc = {
        "user_id": user_id,
        "title": data.title,
        "description": data.description.strip(),
        "created_at": now,
        "updated_at": now,
    }
    doc["_id"] = db[PROJECTS].insert_one(doc).inserted_id
    return doc


def update_project(db: Database, user_id: ObjectId, project_id: str, data: ProjectUpdate) -> dict:
    project = get_owned_project(db, user_id, project_id)
    changes = data.model_dump(exclude_none=True)
    if "description" in changes:
        changes["description"] = changes["description"].strip()
    if changes:
        changes["updated_at"] = _now()
        db[PROJECTS].update_one({"_id": project["_id"]}, {"$set": changes})
        project.update(changes)
    return project


def delete_project(db: Database, user_id: ObjectId, project_id: str) -> None:
    """Delete a project and cascade to its sessions, messages, research runs, documents and document chunks."""
    project = get_owned_project(db, user_id, project_id)
    session_ids = [s["_id"] for s in db[SESSIONS].find({"project_id": project["_id"]}, {"_id": 1})]
    if session_ids:
        db[MESSAGES].delete_many({"session_id": {"$in": session_ids}})
        db[SESSIONS].delete_many({"_id": {"$in": session_ids}})
    db[RESEARCH_RUNS].delete_many({"project_id": project["_id"]})
    db[CHUNKS].delete_many({"project_id": project["_id"]})
    db[DOCUMENTS].delete_many({"project_id": project["_id"]})
    db[PROJECTS].delete_one({"_id": project["_id"]})


def touch_project(db: Database, project_id: ObjectId) -> None:
    db[PROJECTS].update_one({"_id": project_id}, {"$set": {"updated_at": _now()}})
