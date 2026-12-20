from datetime import datetime, timezone

from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from app.core.exceptions import AuthenticationError, ConflictError
from app.core.object_id import parse_object_id
from app.core.security import hash_password, verify_password
from app.db.mongo import USERS
from app.schemas.auth import RegisterRequest

# Verified against when the email is unknown, to keep timing similar.
_DUMMY_HASH = hash_password("not-a-real-password")


def serialize_user(doc: dict) -> dict:
    return {"id": str(doc["_id"]), "name": doc["name"], "email": doc["email"], "created_at": doc["created_at"]}


def register_user(db: Database, data: RegisterRequest) -> dict:
    doc = {
        "name": data.name,
        "email": data.email,
        "hashed_password": hash_password(data.password),
        "created_at": datetime.now(timezone.utc),
    }
    try:
        result = db[USERS].insert_one(doc)
    except DuplicateKeyError:
        raise ConflictError("An account with this email already exists") from None
    doc["_id"] = result.inserted_id
    return doc


def authenticate_user(db: Database, email: str, password: str) -> dict:
    doc = db[USERS].find_one({"email": email})
    if doc is None:
        verify_password(password, _DUMMY_HASH)
        raise AuthenticationError("Incorrect email or password")
    if not verify_password(password, doc["hashed_password"]):
        raise AuthenticationError("Incorrect email or password")
    return doc


def get_user_by_id(db: Database, user_id: str) -> dict | None:
    try:
        oid = parse_object_id(user_id, "User")
    except Exception:
        return None
    return db[USERS].find_one({"_id": oid})
