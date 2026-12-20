"""Project analytics: counts and averages over the project's documents, sessions and `research_runs`.

The project must already be verified as the caller's (get_owned_project); every query filters on that project id.
"""
from bson import ObjectId
from pymongo.database import Database

from app.db.mongo import DOCUMENTS, RESEARCH_RUNS, SESSIONS
from app.schemas.analytics import ProjectAnalytics, RunCounts, SourceUsage


def _avg(total: float, n: int) -> float | None:
    return round(total / n, 2) if n else None


def project_analytics(db: Database, project_id: ObjectId) -> ProjectAnalytics:
    by_status = {
        row["_id"]: row
        for row in db[RESEARCH_RUNS].aggregate([
            {"$match": {"project_id": project_id}},
            {"$group": {
                "_id": "$status", "n": {"$sum": 1}, "duration": {"$sum": {"$ifNull": ["$duration_ms", 0]}},
                "sources": {"$sum": {"$ifNull": ["$sources_count", 0]}}, "doc_sources": {"$sum": {"$ifNull": ["$document_sources", 0]}},
                "web_sources": {"$sum": {"$ifNull": ["$web_sources", 0]}}, "iterations": {"$sum": {"$ifNull": ["$iterations", 0]}},
                "tool_calls": {"$sum": {"$ifNull": ["$tool_calls", 0]}},
            }},
        ])
    }
    done, failed = by_status.get("completed", {}), by_status.get("failed", {})
    n_done, n_failed = done.get("n", 0), failed.get("n", 0)
    return ProjectAnalytics(
        documents=db[DOCUMENTS].count_documents({"project_id": project_id}),
        documents_ready=db[DOCUMENTS].count_documents({"project_id": project_id, "status": "READY"}),
        documents_failed=db[DOCUMENTS].count_documents({"project_id": project_id, "status": "FAILED"}),
        sessions=db[SESSIONS].count_documents({"project_id": project_id}),
        research_runs=RunCounts(
            total=sum(r["n"] for r in by_status.values()), completed=n_done, failed=n_failed,
            success_rate=round(n_done / (n_done + n_failed), 3) if n_done + n_failed else None,
        ),
        avg_duration_ms=_avg(done.get("duration", 0), n_done),
        avg_sources_per_query=_avg(done.get("sources", 0), n_done),
        avg_iterations=_avg(done.get("iterations", 0), n_done),
        avg_tool_calls=_avg(done.get("tool_calls", 0), n_done),
        source_usage=SourceUsage(
            document_sources=done.get("doc_sources", 0), web_sources=done.get("web_sources", 0),
            runs_using_documents=db[RESEARCH_RUNS].count_documents({"project_id": project_id, "status": "completed", "document_sources": {"$gt": 0}}),
            runs_using_web=db[RESEARCH_RUNS].count_documents({"project_id": project_id, "status": "completed", "web_sources": {"$gt": 0}}),
        ),
    )
