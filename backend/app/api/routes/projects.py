from fastapi import APIRouter, Response, status

from app.api.dependencies import CurrentUser, DbDep
from app.schemas.projects import ProjectCreate, ProjectResponse, ProjectUpdate
from app.schemas.sessions import SessionCreate, SessionResponse
from app.services import projects as project_service
from app.services import sessions as session_service

router = APIRouter(prefix="/projects", tags=["projects"])


@router.get("", response_model=list[ProjectResponse])
def list_projects(user: CurrentUser, db: DbDep):
    return [project_service.serialize_project(p) for p in project_service.list_projects(db, user["_id"])]


@router.post("", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED)
def create_project(data: ProjectCreate, user: CurrentUser, db: DbDep):
    return project_service.serialize_project(project_service.create_project(db, user["_id"], data))


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(project_id: str, user: CurrentUser, db: DbDep):
    return project_service.serialize_project(project_service.get_owned_project(db, user["_id"], project_id))


@router.put("/{project_id}", response_model=ProjectResponse)
def update_project(project_id: str, data: ProjectUpdate, user: CurrentUser, db: DbDep):
    return project_service.serialize_project(project_service.update_project(db, user["_id"], project_id, data))


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(project_id: str, user: CurrentUser, db: DbDep) -> Response:
    project_service.delete_project(db, user["_id"], project_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{project_id}/sessions", response_model=list[SessionResponse])
def list_sessions(project_id: str, user: CurrentUser, db: DbDep):
    return [session_service.serialize_session(s) for s in session_service.list_sessions(db, user["_id"], project_id)]


@router.post("/{project_id}/sessions", response_model=SessionResponse, status_code=status.HTTP_201_CREATED)
def create_session(project_id: str, data: SessionCreate, user: CurrentUser, db: DbDep):
    return session_service.serialize_session(session_service.create_session(db, user["_id"], project_id, data))
