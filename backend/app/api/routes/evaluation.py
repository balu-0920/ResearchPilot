from pathlib import Path

from fastapi import APIRouter

from app.api.dependencies import CurrentUser, SettingsDep
from app.core.exceptions import NotFoundError
from app.schemas.common import ErrorResponse
from app.schemas.evaluation import EvaluationReport
from app.services.evaluation import load_report

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


@router.get(
    "/report", response_model=EvaluationReport, summary="Latest internal benchmark report",
    responses={401: {"model": ErrorResponse}, 404: {"model": ErrorResponse, "description": "No report has been generated yet"}},
)
def get_report(user: CurrentUser, settings: SettingsDep):
    """The most recent RAG + agent evaluation (written by `python -m app.services.evaluation.cli`), or the bundled offline
    baseline. Contains no user data. Running an evaluation is a command-line task, not an API call (it is slow and costs LLM calls)."""
    report = load_report(Path(settings.evaluation_report_path))
    if report is None:
        raise NotFoundError("No evaluation report is available yet.")
    return report
