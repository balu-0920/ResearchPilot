"""Session-scoped conversation memory.

History is read from the existing `messages` collection for ONE session and turned into LangChain
messages. There is no global or cross-session memory: the query is always by session_id.
"""
from bson import ObjectId
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pymongo.database import Database

from app.db.mongo import MESSAGES


def load_history(db: Database, session_id: ObjectId, limit: int) -> list[BaseMessage]:
    """The last `limit` messages of the session, oldest first. Call BEFORE storing the new question."""
    if limit <= 0:
        return []
    docs = list(db[MESSAGES].find({"session_id": session_id}).sort([("created_at", -1), ("_id", -1)]).limit(limit))
    docs.reverse()
    history: list[BaseMessage] = []
    for d in docs:
        if d["role"] == "user":
            history.append(HumanMessage(content=d["content"]))
        elif d["role"] == "assistant":
            history.append(AIMessage(content=d["content"]))
    return history
