import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pymongo.database import Database

from app.api.routes import analytics, auth, documents, evaluation, health, messages, projects, rag, research
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.core.middleware import RequestContextMiddleware
from app.services.cache import CachedEmbedder, TTLCache
from app.core.exceptions import (
    AuthenticationError,
    ConflictError,
    InvalidInputError,
    NotFoundError,
    PayloadTooLargeError,
    RateLimitedError,
    ServiceUnavailableError,
    UnsupportedMediaError,
    UpstreamError,
)
from app.db.mongo import create_client, ensure_indexes
from app.services.graph import GraphRuntime, ResearchCheckpoints
from app.services.rag.embeddings import Embedder, EmbeddingService
from app.services.rag.errors import EmbeddingError
from langchain_core.language_models.chat_models import BaseChatModel

from app.services.llm import LLMConfig, build_chat_model
from app.services.rag.vector_store import ensure_vector_index
from app.services.web import RateLimiter, WebResearchService, build_provider

_UNSET = object()

API_DESCRIPTION = (
    "ResearchPilot: upload documents, then ask questions. Answers come from your project's documents (RAG over MongoDB "
    "Atlas Vector Search), from the web, or both, researched by a controlled LangGraph agent. Every answer carries citations "
    "built by the backend from what was really retrieved.\n\n"
    "**Errors** always have the shape `{\"detail\": \"...\"}` with a message that is safe to show to users. "
    "Every response carries an `X-Request-ID` header to quote when reporting a problem."
)
OPENAPI_TAGS = [
    {"name": "auth", "description": "Register, log in, and read the current user."},
    {"name": "projects", "description": "Research projects (one project = one set of documents) and their sessions."},
    {"name": "documents", "description": "Upload, list and delete a project's documents."},
    {"name": "messages", "description": "Chat messages in a research session (with optional progress streaming)."},
    {"name": "rag", "description": "Question answering over one project's documents only."},
    {"name": "research", "description": "Agentic research over documents, the web, or both."},
    {"name": "analytics", "description": "Operational statistics for a project (counts, durations, source usage)."},
    {"name": "evaluation", "description": "Internal benchmark reports for the RAG pipeline and the research agent."},
    {"name": "health", "description": "Liveness and readiness checks."},
]

logger = logging.getLogger("researchpilot")


def _build_llm(settings: Settings) -> BaseChatModel | None:
    """The configured chat model, or None (the app still runs; asking questions then returns a 503 message)."""
    config = LLMConfig.from_settings(settings)
    if config is None:
        return None
    try:
        return build_chat_model(config)
    except Exception as exc:  # invalid provider / bad model configuration
        logger.error("Invalid LLM configuration (%s): %s", type(exc).__name__, exc)
        return None


def create_app(
    settings: Settings | None = None,
    database: Database | None = None,
    embedder: Embedder | None = None,
    llm: "BaseChatModel | None | object" = _UNSET,
    web_service: "WebResearchService | None | object" = _UNSET,
) -> FastAPI:
    """App factory (run with `uvicorn app.main:create_app --factory`).

    `database`, `embedder`, `llm` and `web_service` can be injected (used by tests); otherwise they are built from settings.
    """
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = None
        if database is None:
            client = create_client(settings)
            app.state.db = client[settings.mongodb_database]
        else:
            app.state.db = database
        ensure_indexes(app.state.db)
        app.state.vector_index_status = ensure_vector_index(app.state.db, settings)

        # Load the embedding model ONCE, at start-up (not per request).
        base_embedder = embedder or EmbeddingService(
            settings.embedding_model, settings.embedding_dimension, settings.embedding_query_prefix
        )
        if isinstance(base_embedder, EmbeddingService):
            try:
                base_embedder.load()
            except EmbeddingError as exc:
                logger.error("Embedding model not loaded at start-up (will retry on first use): %s", exc.message)
        # Small in-memory caches (public / deterministic data only; see services/cache.py).
        caches = {
            "query_embeddings": TTLCache(settings.cache_ttl_seconds, settings.cache_max_entries, name="query_embeddings"),
            "web_search": TTLCache(settings.cache_ttl_seconds, settings.cache_max_entries, name="web_search"),
            "web_pages": TTLCache(settings.cache_ttl_seconds, settings.cache_max_entries, name="web_pages"),
        }
        app.state.caches = caches
        use_cache = settings.cache_enabled
        app.state.embedder = CachedEmbedder(base_embedder, caches["query_embeddings"]) if use_cache else base_embedder
        app.state.llm = _build_llm(settings) if llm is _UNSET else llm
        app.state.web_service = (
            WebResearchService(
                settings, build_provider(settings),
                search_cache=caches["web_search"] if use_cache else None, page_cache=caches["web_pages"] if use_cache else None,
            )
            if web_service is _UNSET else web_service
        )
        app.state.web_limiter = RateLimiter(settings.web_rate_limit_per_minute)
        app.state.limiters = {  # per-user sliding windows for the expensive endpoints (dependencies.rate_limited)
            "research": RateLimiter(settings.research_rate_limit_per_minute, label="research"),
            "upload": RateLimiter(settings.upload_rate_limit_per_minute, label="upload"),
            "auth": RateLimiter(settings.auth_rate_limit_per_minute, label="sign-in"),
        }
        app.state.graph_runtime = GraphRuntime(ResearchCheckpoints(settings.research_checkpoint_max_sessions), app.state.web_limiter)
        logger.info("Web search provider: %s", settings.web_search_provider or "not configured")
        logger.info("LLM provider: %s", settings.llm_provider or "not configured")
        logger.info("Connected to MongoDB database %r", app.state.db.name)
        try:
            yield
        finally:
            if client is not None:
                client.close()

    docs_on = settings.expose_api_docs and not settings.is_production
    app = FastAPI(
        title="ResearchPilot API",
        version=settings.app_version,
        description=API_DESCRIPTION,
        openapi_tags=OPENAPI_TAGS,
        lifespan=lifespan,
        docs_url="/docs" if docs_on else None,
        redoc_url=None,
        openapi_url="/openapi.json" if docs_on else None,
    )
    app.state.settings = settings

    # Order matters: the LAST middleware added is the outermost. CORS wraps everything so even 429/500 responses carry
    # CORS headers (otherwise the browser would hide the real error from the frontend).
    app.add_middleware(RequestContextMiddleware, max_upload_bytes=settings.max_upload_bytes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID", "Retry-After"],
        allow_credentials=False,  # tokens travel in the Authorization header, never in cookies
    )

    @app.exception_handler(NotFoundError)
    async def _not_found(_: Request, exc: NotFoundError):
        return JSONResponse(status_code=404, content={"detail": exc.message})

    @app.exception_handler(ConflictError)
    async def _conflict(_: Request, exc: ConflictError):
        return JSONResponse(status_code=409, content={"detail": exc.message})

    @app.exception_handler(AuthenticationError)
    async def _auth_error(_: Request, exc: AuthenticationError):
        return JSONResponse(status_code=401, content={"detail": exc.message}, headers={"WWW-Authenticate": "Bearer"})

    @app.exception_handler(InvalidInputError)
    async def _invalid(_: Request, exc: InvalidInputError):
        return JSONResponse(status_code=422, content={"detail": exc.message})

    @app.exception_handler(PayloadTooLargeError)
    async def _too_large(_: Request, exc: PayloadTooLargeError):
        return JSONResponse(status_code=413, content={"detail": exc.message})

    @app.exception_handler(UnsupportedMediaError)
    async def _unsupported(_: Request, exc: UnsupportedMediaError):
        return JSONResponse(status_code=415, content={"detail": exc.message})

    @app.exception_handler(ServiceUnavailableError)
    async def _unavailable(_: Request, exc: ServiceUnavailableError):
        return JSONResponse(status_code=503, content={"detail": exc.message})

    @app.exception_handler(RateLimitedError)
    async def _rate_limited(_: Request, exc: RateLimitedError):
        return JSONResponse(status_code=429, content={"detail": exc.message}, headers={"Retry-After": str(exc.retry_after)})

    @app.exception_handler(UpstreamError)
    async def _upstream(_: Request, exc: UpstreamError):
        return JSONResponse(status_code=502, content={"detail": exc.message})

    @app.get("/api/health", tags=["health"], include_in_schema=False)
    def legacy_health(request: Request):
        request.app.state.db.command("ping")
        return {"status": "ok"}

    app.include_router(health.router)  # GET /health and GET /health/ready (unauthenticated, no secrets)

    app.include_router(auth.router, prefix="/api")
    app.include_router(projects.router, prefix="/api")
    app.include_router(messages.router, prefix="/api")
    app.include_router(documents.router, prefix="/api")
    app.include_router(rag.router, prefix="/api")
    app.include_router(research.router, prefix="/api")
    app.include_router(analytics.router, prefix="/api")
    app.include_router(evaluation.router, prefix="/api")
    return app
