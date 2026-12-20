from datetime import datetime

from pydantic import BaseModel, Field, field_validator


def _clean_title(v: str) -> str:
    v = v.strip()
    if not v:
        raise ValueError("Title must not be blank")
    return v


class ProjectCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    description: str = Field("", max_length=2000)

    _title = field_validator("title")(_clean_title)


class ProjectUpdate(BaseModel):
    title: str | None = Field(None, min_length=1, max_length=120)
    description: str | None = Field(None, max_length=2000)

    @field_validator("title")
    @classmethod
    def _title(cls, v: str | None) -> str | None:
        return None if v is None else _clean_title(v)


class ProjectResponse(BaseModel):
    id: str
    title: str
    description: str
    created_at: datetime
    updated_at: datetime
