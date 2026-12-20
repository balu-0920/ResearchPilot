from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class DocumentResponse(BaseModel):
    id: str
    project_id: str
    filename: str
    file_type: Literal["pdf", "docx", "txt", "md"]
    file_size: int
    status: Literal["UPLOADED", "PROCESSING", "READY", "FAILED"]
    chunk_count: int
    error: str | None = None
    created_at: datetime
    updated_at: datetime
