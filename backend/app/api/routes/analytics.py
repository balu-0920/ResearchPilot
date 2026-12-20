from fastapi import APIRouter

from app.api.dependencies import CurrentUser, DbDep
from app.schemas.analytics import ProjectAnalytics
from app.schemas.common import ErrorResponse
from app.services.analytics import project_analytics
from app.services.projects import get_owned_project

router = APIRouter(tags=["analytics"])


@router.get(
    "/projects/{project_id}/analytics", response_model=ProjectAnalytics, summary="Project statistics",
    responses={401: {"model": ErrorResponse}, 404: {"model": ErrorResponse, "description": "Project not found (or not yours)"}},
)
def get_project_analytics(project_id: str, user: CurrentUser, db: DbDep):
    """Documents, sessions, research runs (success / failure), average duration and sources per query, and document vs web usage."""
    project = get_owned_project(db, user["_id"], project_id)  # ownership first
    return project_analytics(db, project["_id"])
