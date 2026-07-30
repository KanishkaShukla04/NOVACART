"""Authentication endpoints for NovaCart Intelligence."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, Field

from app.auth.dependencies import (
    CredentialsError,
    CurrentUser,
    User,
    UserInDB,
    authenticate_user,
    get_user_store,
)
from app.auth.jwt_handler import (
    JWTError,
    TokenType,
    create_access_token,
    create_token_bundle,
    decode_token,
)
from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/auth", tags=["Authentication"])


class LoginRequest(BaseModel):
    """JSON credentials payload."""

    username: str = Field(min_length=1, max_length=128, examples=["admin"])
    password: str = Field(min_length=1, max_length=256, examples=["password123"])

    model_config = {"extra": "forbid", "str_strip_whitespace": True}


class TokenResponse(BaseModel):
    """OAuth2-compatible token response."""

    access_token: str
    refresh_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(gt=0, description="Access token lifetime in seconds.")
    issued_at: datetime = Field(default_factory=lambda: datetime.now(tz=timezone.utc))
    username: str
    roles: list[str] = Field(default_factory=list)
    scopes: list[str] = Field(default_factory=list)


class AccessTokenResponse(BaseModel):
    """Response for a refresh exchange (access token only)."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(gt=0)


class RefreshRequest(BaseModel):
    """Payload carrying a previously issued refresh token."""

    refresh_token: str = Field(min_length=20, max_length=4_096)

    model_config = {"extra": "forbid", "str_strip_whitespace": True}


def _issue(user: UserInDB, settings: Settings) -> TokenResponse:
    bundle = create_token_bundle(
        user.user_id,
        username=user.username,
        email=user.email,
        roles=user.roles,
        scopes=user.scopes,
        settings=settings,
    )
    logger.info(
        "issued token pair",
        extra={
            "username": user.username,
            "roles": user.roles,
            "expires_in": bundle.expires_in,
        },
    )
    return TokenResponse(
        access_token=bundle.access_token,
        refresh_token=bundle.refresh_token,
        expires_in=bundle.expires_in,
        username=user.username,
        roles=user.roles,
        scopes=user.scopes,
    )


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate with form-encoded credentials",
    description=(
        "OAuth2 password flow endpoint used by the interactive docs. "
        "Seeded credentials: username 'admin', password 'password123'."
    ),
    responses={401: {"description": "Invalid username or password"}},
)
async def login(
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
    settings: Annotated[Settings, Depends(get_settings)],
) -> TokenResponse:
    user = authenticate_user(form_data.username, form_data.password)
    if user is None:
        raise CredentialsError("Incorrect username or password")
    return _issue(user, settings)


@router.post(
    "/token",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate with a JSON payload",
    responses={401: {"description": "Invalid username or password"}},
)
async def login_json(
    payload: LoginRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> TokenResponse:
    user = authenticate_user(payload.username, payload.password)
    if user is None:
        raise CredentialsError("Incorrect username or password")
    return _issue(user, settings)


@router.post(
    "/refresh",
    response_model=AccessTokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Exchange a refresh token for a new access token",
    responses={401: {"description": "Refresh token invalid or expired"}},
)
async def refresh(
    payload: RefreshRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> AccessTokenResponse:
    try:
        claims = decode_token(
            payload.refresh_token, expected_type=TokenType.REFRESH, settings=settings
        )
    except JWTError as exc:
        logger.info("refresh rejected", extra={"reason": exc.reason})
        raise CredentialsError(exc.message) from exc

    user = next(
        (u for u in get_user_store().values() if u.user_id == claims.sub), None
    )
    if user is None or user.disabled:
        raise CredentialsError("User no longer exists or is disabled")

    token = create_access_token(
        user.user_id,
        username=user.username,
        email=user.email,
        roles=user.roles,
        scopes=user.scopes,
        settings=settings,
    )
    logger.info("issued refreshed access token", extra={"username": user.username})
    return AccessTokenResponse(
        access_token=token, expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60
    )


@router.get(
    "/me",
    response_model=User,
    status_code=status.HTTP_200_OK,
    summary="Return the authenticated user profile",
    responses={401: {"description": "Missing or invalid access token"}},
)
async def read_current_user(current_user: CurrentUser) -> User:
    return current_user


@router.post(
    "/verify",
    status_code=status.HTTP_200_OK,
    summary="Validate the supplied access token",
    responses={401: {"description": "Token invalid or expired"}},
)
async def verify(current_user: CurrentUser) -> dict[str, object]:
    return {
        "valid": True,
        "username": current_user.username,
        "roles": current_user.roles,
        "scopes": current_user.scopes,
    }


@router.post(
    "/logout",
    status_code=status.HTTP_200_OK,
    summary="Log the caller out",
    description=(
        "Tokens are stateless, so the server records the event and the client "
        "must discard its stored credentials."
    ),
)
async def logout(current_user: CurrentUser) -> dict[str, str]:
    logger.info("user logged out", extra={"username": current_user.username})
    return {"message": "Logged out. Discard the stored access and refresh tokens."}


__all__ = [
    "AccessTokenResponse",
    "LoginRequest",
    "RefreshRequest",
    "TokenResponse",
    "router",
]