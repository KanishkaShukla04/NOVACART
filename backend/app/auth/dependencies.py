"""FastAPI authentication dependencies and the seeded in-memory user store."""

from __future__ import annotations

import secrets
from functools import lru_cache
from typing import Annotated, Final

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel, Field

from app.auth.jwt_handler import (
    JWTError,
    TokenClaims,
    TokenType,
    decode_token,
    hash_password,
    verify_password,
)
from app.core.config import Settings, get_settings
from app.core.logging import bind_user_id, get_logger

logger = get_logger(__name__)

oauth2_scheme: Final[OAuth2PasswordBearer] = OAuth2PasswordBearer(
    tokenUrl=f"{get_settings().API_V1_PREFIX}/auth/login",
    scheme_name="OAuth2 Password Bearer",
    description="Obtain a token from /auth/login and send it as 'Authorization: Bearer <token>'.",
    auto_error=False,
)

# Seeded demo credentials. Replace with a real user repository in production.
SEED_USERNAME: Final[str] = "admin"
SEED_PASSWORD: Final[str] = "password123"


class User(BaseModel):
    """Public representation of an authenticated user."""

    user_id: str
    username: str
    email: str
    full_name: str | None = None
    roles: list[str] = Field(default_factory=list)
    scopes: list[str] = Field(default_factory=list)
    disabled: bool = False


class UserInDB(User):
    """Internal user record including the stored password hash."""

    hashed_password: str


class CredentialsError(HTTPException):
    """401 with an RFC 6750 compliant challenge header."""

    def __init__(self, detail: str = "Could not validate credentials") -> None:
        super().__init__(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=detail,
            headers={"WWW-Authenticate": "Bearer"},
        )


class PermissionError_(HTTPException):
    """403 for authenticated callers lacking the required role or scope."""

    def __init__(self, detail: str = "Insufficient permissions") -> None:
        super().__init__(status_code=status.HTTP_403_FORBIDDEN, detail=detail)


@lru_cache(maxsize=1)
def get_user_store() -> dict[str, UserInDB]:
    """Return the process-wide in-memory user store, seeded on first access."""
    admin = UserInDB(
        user_id="usr-0001",
        username=SEED_USERNAME,
        email="admin@novacart.io",
        full_name="NovaCart Administrator",
        roles=["admin"],
        scopes=["chat:read", "chat:write", "documents:read", "documents:write", "admin:all"],
        disabled=False,
        hashed_password=hash_password(SEED_PASSWORD),
    )
    logger.info("seeded in-memory user store", extra={"users": 1, "seed_user": admin.username})
    return {admin.username: admin}


def get_user(username: str) -> UserInDB | None:
    """Look up a user by username (case-insensitive)."""
    return get_user_store().get(username.strip().lower())


def authenticate_user(username: str, password: str) -> UserInDB | None:
    """Validate credentials, returning the user record or ``None``.

    Performs a dummy hash comparison for unknown usernames so that response
    timing does not reveal whether an account exists.
    """
    user = get_user(username)
    if user is None:
        verify_password(password, hash_password(secrets.token_urlsafe(16)))
        logger.info("authentication failed: unknown user")
        return None
    if not verify_password(password, user.hashed_password):
        logger.info("authentication failed: bad password", extra={"username": user.username})
        return None
    if user.disabled:
        logger.info("authentication failed: disabled account", extra={"username": user.username})
        return None
    return user


async def get_current_user(
    token: Annotated[str | None, Depends(oauth2_scheme)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> User:
    """Resolve the authenticated user from the bearer access token."""
    if not token:
        raise CredentialsError("Missing authentication credentials")

    try:
        claims: TokenClaims = decode_token(
            token, expected_type=TokenType.ACCESS, settings=settings
        )
    except JWTError as exc:
        logger.info("token rejected", extra={"reason": exc.reason})
        raise CredentialsError(exc.message) from exc

    user = get_user(claims.username or claims.sub)
    if user is None:
        raise CredentialsError("User no longer exists")

    bind_user_id(user.user_id)
    return User(**user.model_dump(exclude={"hashed_password"}))


async def get_current_active_user(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    """Reject tokens belonging to deactivated accounts."""
    if current_user.disabled:
        raise PermissionError_("User account is disabled")
    return current_user


CurrentUser = Annotated[User, Depends(get_current_active_user)]


async def get_optional_user(
    token: Annotated[str | None, Depends(oauth2_scheme)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> User | None:
    """Resolve the user when a valid token is present; otherwise return ``None``."""
    if not token:
        return None
    try:
        return await get_current_user(token, settings)
    except HTTPException:
        return None


class RequireRoles:
    """Dependency factory requiring the caller to hold one of ``roles``."""

    def __init__(self, *roles: str) -> None:
        if not roles:
            raise ValueError("at least one role is required")
        self.roles = {role.strip().lower() for role in roles}

    async def __call__(self, current_user: CurrentUser) -> User:
        held = {role.lower() for role in current_user.roles}
        if "admin" in held or self.roles & held:
            return current_user
        logger.warning(
            "authorization denied",
            extra={"username": current_user.username, "required": sorted(self.roles)},
        )
        raise PermissionError_("Requires one of roles: " + ", ".join(sorted(self.roles)))


class RequireScopes:
    """Dependency factory requiring the caller to hold all of ``scopes``."""

    def __init__(self, *scopes: str) -> None:
        if not scopes:
            raise ValueError("at least one scope is required")
        self.scopes = {scope.strip() for scope in scopes}

    async def __call__(self, current_user: CurrentUser) -> User:
        missing = self.scopes - set(current_user.scopes)
        if not missing:
            return current_user
        raise PermissionError_("Missing scopes: " + ", ".join(sorted(missing)))


require_admin = RequireRoles("admin")

__all__ = [
    "CredentialsError",
    "CurrentUser",
    "RequireRoles",
    "RequireScopes",
    "SEED_PASSWORD",
    "SEED_USERNAME",
    "User",
    "UserInDB",
    "authenticate_user",
    "get_current_active_user",
    "get_current_user",
    "get_optional_user",
    "get_user",
    "get_user_store",
    "oauth2_scheme",
    "require_admin",
]