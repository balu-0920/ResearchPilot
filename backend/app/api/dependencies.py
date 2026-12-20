from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_core.language_models.chat_models import BaseChatModel
from pymongo.database import Database

from app.core.config import Settings, get_settings
from app.core.logging import bind as bind_log_context
from app.core.security import decode_access_token
from app.services.rag.embeddings import Embedder
from app.services.auth import get_user_by_id
from app.services.graph.service import GraphRuntime
from app.services.web import RateLimiter, WebResearchService

bearer_scheme = HTTPBearer(auto_error=False)


def get_db(request: Request) -> Database:
    return request.app.state.db


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_embedder(request: Request) -> Embedder:
    return request.app.state.embedder


def get_llm(request: Request) -> BaseChatModel | None:
    return request.app.state.llm


def get_web_service(request: Request) -> WebResearchService | None:
    return request.app.state.web_service


def get_web_limiter(request: Request) -> RateLimiter:
    return request.app.state.web_limiter


DbDep = Annotated[Database, Depends(get_db)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
LLMDep = Annotated[BaseChatModel | None, Depends(get_llm)]
def get_graph_runtime(request: Request) -> GraphRuntime:
    return request.app.state.graph_runtime


GraphRuntimeDep = Annotated[GraphRuntime, Depends(get_graph_runtime)]
WebServiceDep = Annotated[WebResearchService | None, Depends(get_web_service)]
WebLimiterDep = Annotated[RateLimiter, Depends(get_web_limiter)]
SettingsDep = Annotated[Settings, Depends(get_app_settings)]


def get_current_user(
    db: DbDep,
    settings: SettingsDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> dict:
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None:
        raise unauthorized
    user_id = decode_access_token(credentials.credentials, settings)
    if user_id is None:
        raise unauthorized
    user = get_user_by_id(db, user_id)
    if user is None:
        raise unauthorized
    bind_log_context(user_id=user["_id"])
    return user


CurrentUser = Annotated[dict, Depends(get_current_user)]


def rate_limited_by_ip(bucket: str):
    """Like `rate_limited` for endpoints without a user yet (login, register): keyed by the client address.

    Behind a reverse proxy every request shares the proxy's address unless the proxy is configured to pass the real client IP
    to uvicorn (`--proxy-headers --forwarded-allow-ips`); see the README.
    """

    def check(request: Request) -> None:
        if not request.app.state.settings.rate_limit_enabled:
            return
        request.app.state.limiters[bucket].check(request.client.host if request.client else "unknown")

    return Depends(check)


def rate_limited(bucket: str):
    """Dependency factory: per-user sliding-window limit for an expensive endpoint ("research" | "upload").

    Runs AFTER authentication (so anonymous callers get 401, not 429) and is a no-op when RATE_LIMIT_ENABLED=false.
    """

    def check(request: Request, user: CurrentUser) -> None:
        if not request.app.state.settings.rate_limit_enabled:
            return
        request.app.state.limiters[bucket].check(str(user["_id"]))

    return Depends(check)
