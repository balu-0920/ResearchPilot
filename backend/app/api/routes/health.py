import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.schemas.health import HealthResponse, ReadinessCheck, ReadinessResponse
from app.services.rag.embeddings import EmbeddingService

logger = logging.getLogger("researchpilot.health")
router = APIRouter(tags=["health"])


def _ping(request: Request) -> bool:
    try:
        request.app.state.db.command("ping")
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("health: database ping failed (%s)", type(exc).__name__)
        return False


@router.get(
    "/health", response_model=HealthResponse, summary="Liveness check",
    responses={503: {"model": HealthResponse, "description": "The database is unreachable"}},
)
def health(request: Request):
    """Cheap check for load balancers and Docker: is the API up and is MongoDB reachable?"""
    version = request.app.state.settings.app_version
    if _ping(request):
        return HealthResponse(status="ok", database="connected", version=version)
    return JSONResponse(status_code=503, content=HealthResponse(status="degraded", database="unavailable", version=version).model_dump())


@router.get(
    "/health/ready", response_model=ReadinessResponse, summary="Readiness check",
    responses={503: {"model": ReadinessResponse, "description": "A critical dependency is not available"}},
)
def ready(request: Request):
    """Deeper check: MongoDB, the vector index, the embedding model and which optional services are configured."""
    state, settings = request.app.state, request.app.state.settings
    checks: dict[str, ReadinessCheck] = {}

    checks["database"] = ReadinessCheck(status="ok" if _ping(request) else "unavailable")
    index = getattr(state, "vector_index_status", "unavailable")
    checks["vector_index"] = (
        ReadinessCheck(status="ok", detail=index) if index in ("exists", "created")
        else ReadinessCheck(status="unavailable", detail="vector index was built for a different embedding dimension: recreate it and re-embed")
        if index == "dimension_mismatch"
        else ReadinessCheck(status="unavailable", detail="Atlas Vector Search is not available on this MongoDB")
    )
    embedder = state.embedder
    inner = getattr(embedder, "_inner", embedder)
    if isinstance(inner, EmbeddingService) and not inner.loaded:
        checks["embeddings"] = ReadinessCheck(status="unavailable", detail="embedding model not loaded yet")
    else:
        checks["embeddings"] = ReadinessCheck(status="ok")
    checks["llm"] = ReadinessCheck(status="ok") if state.llm is not None else ReadinessCheck(status="not_configured", detail="answers are disabled")
    web = state.web_service
    checks["web_search"] = ReadinessCheck(status="ok") if web is not None and web.configured else ReadinessCheck(status="not_configured", detail="web research is disabled")
    checks["configuration"] = ReadinessCheck(status="ok")  # Settings validated at start-up (JWT secret, CORS, limits)

    critical = ("database", "vector_index", "embeddings", "configuration")
    ok = all(checks[name].status == "ok" for name in critical)
    body = ReadinessResponse(status="ready" if ok else "not_ready", version=settings.app_version, environment=settings.app_env, checks=checks)
    return body if ok else JSONResponse(status_code=503, content=body.model_dump())
