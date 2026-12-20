from fastapi import APIRouter, Response, status

from app.api.dependencies import CurrentUser, DbDep, SettingsDep, rate_limited_by_ip
from app.schemas.common import ErrorResponse
from app.core.security import create_access_token
from app.schemas.auth import LoginRequest, RegisterRequest, TokenResponse, UserResponse
from app.services.auth import authenticate_user, register_user, serialize_user

router = APIRouter(prefix="/auth", tags=["auth"])


def _token_response(user: dict, settings) -> TokenResponse:
    return TokenResponse(
        access_token=create_access_token(str(user["_id"]), settings),
        user=UserResponse(**serialize_user(user)),
    )


@router.post(
    "/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED, dependencies=[rate_limited_by_ip("auth")],
    responses={409: {"model": ErrorResponse, "description": "Email already registered"}, 422: {"model": ErrorResponse}, 429: {"model": ErrorResponse, "description": "Too many attempts"}},
)
def register(data: RegisterRequest, db: DbDep, settings: SettingsDep):
    return _token_response(register_user(db, data), settings)


@router.post(
    "/login", response_model=TokenResponse, dependencies=[rate_limited_by_ip("auth")],
    responses={401: {"model": ErrorResponse, "description": "Incorrect email or password"}, 429: {"model": ErrorResponse, "description": "Too many attempts"}},
)
def login(data: LoginRequest, db: DbDep, settings: SettingsDep):
    return _token_response(authenticate_user(db, data.email, data.password), settings)


@router.get("/me", response_model=UserResponse)
def me(user: CurrentUser):
    return serialize_user(user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(user: CurrentUser) -> Response:
    """Tokens are stateless; the client discards its token. Kept as a hook for
    future server-side revocation."""
    return Response(status_code=status.HTTP_204_NO_CONTENT)
