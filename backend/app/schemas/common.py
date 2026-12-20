from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    """Every error body. `detail` is a short message that is safe to show to users (never a stack trace)."""

    detail: str = Field(..., examples=["Session not found"])
