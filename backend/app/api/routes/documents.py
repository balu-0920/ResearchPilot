from fastapi import APIRouter, BackgroundTasks, Response, UploadFile, status

from app.api.dependencies import CurrentUser, DbDep, EmbedderDep, SettingsDep, rate_limited
from app.schemas.common import ErrorResponse
from app.schemas.documents import DocumentResponse
from app.services import documents as document_service
from app.services.documents.ingestion import process_document

router = APIRouter(tags=["documents"])


@router.post(
    "/projects/{project_id}/documents/upload", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED,
    dependencies=[rate_limited("upload")],
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid access token"},
        404: {"model": ErrorResponse, "description": "Project not found (or not yours)"},
        413: {"model": ErrorResponse, "description": "File larger than MAX_DOCUMENT_SIZE_MB"},
        415: {"model": ErrorResponse, "description": "Not a PDF, DOCX or TXT file, or the content doesn't match the extension"},
        422: {"model": ErrorResponse, "description": "Empty file or unsafe filename"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded; see the Retry-After header"},
    },
)
def upload_document(
    project_id: str,
    file: UploadFile,
    background: BackgroundTasks,
    user: CurrentUser,
    db: DbDep,
    settings: SettingsDep,
    embedder: EmbedderDep,
):
    """Validate and record the upload, then process it (extract, chunk, embed, store) in the background."""
    content = file.file.read(settings.max_upload_bytes + 1)  # read at most limit+1 bytes
    doc = document_service.create_upload(db, user["_id"], project_id, file.filename, content, settings, file.content_type)
    background.add_task(process_document, db, embedder, settings, doc["_id"], content, doc["file_type"])
    return document_service.serialize_document(doc)


@router.get("/projects/{project_id}/documents", response_model=list[DocumentResponse])
def list_documents(project_id: str, user: CurrentUser, db: DbDep):
    return [document_service.serialize_document(d) for d in document_service.list_documents(db, user["_id"], project_id)]


@router.get("/documents/{document_id}", response_model=DocumentResponse)
def get_document(document_id: str, user: CurrentUser, db: DbDep):
    return document_service.serialize_document(document_service.get_owned_document(db, user["_id"], document_id))


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: str, user: CurrentUser, db: DbDep) -> Response:
    document_service.delete_document(db, user["_id"], document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
