"""Shape of the documents stored in MongoDB (documentation + typing aid).

Collections are accessed with plain dicts through PyMongo; these TypedDicts
describe the stored shape. Future phases will add collections for documents,
chunks, embeddings, sources, citations, research runs and agent executions.
"""
from datetime import datetime
from typing import Literal, TypedDict

from bson import ObjectId

MessageRole = Literal["user", "assistant", "system"]
DocumentStatus = Literal["UPLOADED", "PROCESSING", "READY", "FAILED"]


class UserDoc(TypedDict):
    _id: ObjectId
    name: str
    email: str
    hashed_password: str
    created_at: datetime


class ProjectDoc(TypedDict):
    _id: ObjectId
    user_id: ObjectId
    title: str
    description: str
    created_at: datetime
    updated_at: datetime


class SessionDoc(TypedDict):
    _id: ObjectId
    project_id: ObjectId
    title: str
    created_at: datetime
    updated_at: datetime


class MessageDoc(TypedDict):
    _id: ObjectId
    session_id: ObjectId
    role: MessageRole
    content: str
    created_at: datetime


class DocumentDoc(TypedDict, total=False):
    _id: ObjectId
    project_id: ObjectId
    filename: str
    file_type: str  # "pdf" | "docx" | "txt" | "md"
    file_size: int
    status: DocumentStatus
    chunk_count: int
    error: str | None  # safe, user-facing message when status == FAILED
    created_at: datetime
    updated_at: datetime


class ChunkDoc(TypedDict):
    _id: ObjectId
    document_id: ObjectId
    project_id: ObjectId  # every chunk carries its project so retrieval can be scoped to it
    chunk_index: int
    text: str
    embedding: list[float]  # 384 floats for bge-small-en-v1.5; never sent to the frontend
    metadata: dict  # {"filename": str, "page": int | None}
    created_at: datetime
