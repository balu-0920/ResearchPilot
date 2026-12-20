"""What an evaluation runs against: a database, an embedder, an LLM, optional web research, and a throw-away workspace.

The evaluators never create these themselves, so the same code runs in three situations:
* live        - the real configuration (Atlas, the real embedding model, the real LLM and search provider);
* offline     - deterministic test doubles (see cli.py): proves the harness works without keys, says nothing about model quality;
* unit tests  - the same doubles with mongomock.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone

from bson import ObjectId

from app.core.config import Settings
from app.db.mongo import DOCUMENTS
from app.schemas.projects import ProjectCreate
from app.schemas.sessions import SessionCreate
from app.services.documents.ingestion import process_document
from app.services.evaluation.datasets import SAMPLE_DIR
from app.services.graph.service import GraphRuntime
from app.services.projects import create_project
from app.services.sessions import create_session


@dataclass
class EvalEnvironment:
    db: object
    embedder: object
    llm: object | None
    settings: Settings
    web_service: object | None
    runtime: GraphRuntime
    user_id: ObjectId
    mode: str  # "live" | "offline"
    description: dict = field(default_factory=dict)  # shown in the report: which embedder / LLM / web / vector search
    project_id: ObjectId | None = None
    scenario_hook: object | None = None  # offline only: callable(scenario_name) that re-scripts the web doubles

    def new_session(self) -> dict:
        return create_session(self.db, self.user_id, str(self.project_id), SessionCreate(title="evaluation"))


def ingest_corpus(env: EvalEnvironment) -> ObjectId:
    """Create a project owned by the evaluation user and ingest `sample_data/*.txt` into it (synchronously)."""
    project = create_project(env.db, env.user_id, ProjectCreate(title="ResearchPilot evaluation corpus", description="Created by the evaluation run"))
    for path in sorted(SAMPLE_DIR.glob("*.txt")):
        content = path.read_bytes()
        now = datetime.now(timezone.utc)
        doc_id = env.db[DOCUMENTS].insert_one({
            "project_id": project["_id"], "filename": path.name, "file_type": "txt", "file_size": len(content), "status": "UPLOADED",
            "chunk_count": 0, "error": None, "created_at": now, "updated_at": now,
        }).inserted_id
        process_document(env.db, env.embedder, env.settings, doc_id, content, "txt")
    env.project_id = project["_id"]
    ready = env.db[DOCUMENTS].count_documents({"project_id": project["_id"], "status": "READY"})
    if ready != len(list(SAMPLE_DIR.glob("*.txt"))):
        raise RuntimeError(f"Only {ready} of the sample documents were processed; check the embedder and the database.")
    return project["_id"]
