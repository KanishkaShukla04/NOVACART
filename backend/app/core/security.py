"""Authentication and authorization primitives for NovaCart Intelligence.

Provides password hashing, JWT issuance/verification and FastAPI
dependencies for extracting the authenticated principal from a request.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import Annotated, Any, Final

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from passlib.context import CryptContext
from pydantic import BaseModel, Field, ValidationError

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_settings: Final[Settings] = get_settings()

_pwd_context: Final[CryptContext] = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto",
    bcrypt__rounds=_settings.PASSWORD_BCRYPT_ROUNDS,
)

bearer_scheme: Final[HTTPBearer] = HTTPBearer(
    scheme_name="JWT Bearer",
    description="Provide the access token issued by the NovaCart auth endpoints.",
    auto_error=False,
)


class TokenType(StrEnum):
    """Discriminator embedded in every issued token."""

    ACCESS = "access"
    REFRESH = "refresh"


class Role(StrEnum):
    """Coarse-grained authorization roles."""

    ADMIN = "admin"
    ANALYST = "analyst"
    SERVICE = "service"
    VIEWER = "viewer"


class TokenPayload(BaseModel):
    """Validated representation of a decoded JWT."""

    sub: str
    jti: str
    typ: TokenType
    iat: datetime
    exp: datetime
    nbf: datetime | None = None
    iss: str | None = None
    aud: str | None = None
    roles: list[Role] = Field(default_factory=list)
    scopes: list[str] = Field(default_factory=list)
    email: str | None = None
    tenant_id: str | None = None


class TokenPair(BaseModel):
    """Access/refresh token response envelope."""

    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


class Principal(BaseModel):
    """Authenticated caller resolved from a bearer token."""

    subject: str
    token_id: str
    roles: list[Role] = Field(default_factory=list)
    scopes: list[str] = Field(default_factory=list)
    email: str | None = None
    tenant_id: str | None = None
    expires_at: datetime

    def has_role(self, *roles: Role) -> bool:
        return bool(set(roles) & set(self.roles))

    def has_scope(self, *scopes: str) -> bool:
        return bool(set(scopes) & set(self.scopes))


class AuthenticationError(HTTPException):
    """401 with a spec-compliant ``WWW-Authenticate`` challenge."""

    def __init__(self, detail: str = "Could not validate credentials") -> None:
        super().__init__(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=detail,
            headers={"WWW-Authenticate": "Bearer"},
        )


class AuthorizationError(HTTPException):
    """403 for authenticated but insufficiently privileged callers."""

    def __init__(self, detail: str = "Insufficient permissions") -> None:
        super().__init__(status_code=status.HTTP_403_FORBIDDEN, detail=detail)


# ---------------------------------------------------------------------- #
# Password hashing
# ---------------------------------------------------------------------- #
def hash_password(password: str) -> str:
    """Return a bcrypt hash of ``password``."""
    if not password:
        raise ValueError("password must not be empty")
    return _pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Constant-time verification of ``plain_password`` against a stored hash."""
    try:
        return _pwd_context.verify(plain_password, hashed_password)
    except (ValueError, TypeError):
        logger.warning("password verification failed against malformed hash")
        return False


def needs_rehash(hashed_password: str) -> bool:
    """Report whether a stored hash uses outdated parameters."""
    return _pwd_context.needs_update(hashed_password)


# ---------------------------------------------------------------------- #
# Token issuance
# ---------------------------------------------------------------------- #
def _encode(
    *,
    subject: str,
    token_type: TokenType,
    expires_delta: timedelta,
    claims: dict[str, Any] | None = None,
    settings: Settings | None = None,
) -> str:
    cfg = settings or get_settings()
    now = datetime.now(tz=timezone.utc)
    payload: dict[str, Any] = {
        "sub": subject,
        "jti": uuid.uuid4().hex,
        "typ": token_type.value,
        "iat": now,
        "nbf": now,
        "exp": now + expires_delta,
        "iss": cfg.JWT_ISSUER,
        "aud": cfg.JWT_AUDIENCE,
    }
    if claims:
        payload.update({k: v for k, v in claims.items() if k not in payload})

    return jwt.encode(
        payload,
        cfg.JWT_SECRET_KEY.get_secret_value(),
        algorithm=cfg.JWT_ALGORITHM,
    )


def create_access_token(
    subject: str,
    *,
    roles: list[Role] | list[str] | None = None,
    scopes: list[str] | None = None,
    email: str | None = None,
    tenant_id: str | None = None,
    expires_delta: timedelta | None = None,
    extra_claims: dict[str, Any] | None = None,
    settings: Settings | None = None,
) -> str:
    """Issue a short-lived access token for ``subject``."""
    cfg = settings or get_settings()
    claims: dict[str, Any] = {
        "roles": [str(role) for role in (roles or [])],
        "scopes": list(scopes or []),
    }
    if email:
        claims["email"] = email
    if tenant_id:
        claims["tenant_id"] = tenant_id
    if extra_claims:
        claims.update(extra_claims)

    return _encode(
        subject=subject,
        token_type=TokenType.ACCESS,
        expires_delta=expires_delta
        or timedelta(minutes=cfg.ACCESS_TOKEN_EXPIRE_MINUTES),
        claims=claims,
        settings=cfg,
    )


def create_refresh_token(
    subject: str,
    *,
    expires_delta: timedelta | None = None,
    extra_claims: dict[str, Any] | None = None,
    settings: Settings | None = None,
) -> str:
    """Issue a long-lived refresh token for ``subject``."""
    cfg = settings or get_settings()
    return _encode(
        subject=subject,
        token_type=TokenType.REFRESH,
        expires_delta=expires_delta
        or timedelta(minutes=cfg.REFRESH_TOKEN_EXPIRE_MINUTES),
        claims=extra_claims,
        settings=cfg,
    )


def create_token_pair(
    subject: str,
    *,
    roles: list[Role] | list[str] | None = None,
    scopes: list[str] | None = None,
    email: str | None = None,
    tenant_id: str | None = None,
    settings: Settings | None = None,
) -> TokenPair:
    """Issue a matched access/refresh token pair."""
    cfg = settings or get_settings()
    return TokenPair(
        access_token=create_access_token(
            subject,
            roles=roles,
            scopes=scopes,
            email=email,
            tenant_id=tenant_id,
            settings=cfg,
        ),
        refresh_token=create_refresh_token(subject, settings=cfg),
        expires_in=cfg.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


# ---------------------------------------------------------------------- #
# Token verification
# ---------------------------------------------------------------------- #
def decode_token(
    token: str,
    *,
    expected_type: TokenType = TokenType.ACCESS,
    settings: Settings | None = None,
) -> TokenPayload:
    """Decode and validate ``token``, raising :class:`AuthenticationError` on failure."""
    cfg = settings or get_settings()
    try:
        raw = jwt.decode(
            token,
            cfg.JWT_SECRET_KEY.get_secret_value(),
            algorithms=[cfg.JWT_ALGORITHM],
            audience=cfg.JWT_AUDIENCE,
            issuer=cfg.JWT_ISSUER,
            leeway=cfg.JWT_LEEWAY_SECONDS,
            options={
                "require": ["sub", "exp", "iat", "jti", "typ", "iss", "aud"],
                "verify_signature": True,
                "verify_exp": True,
                "verify_nbf": True,
                "verify_iat": True,
                "verify_aud": True,
                "verify_iss": True,
            },
        )
    except jwt.ExpiredSignatureError as exc:
        logger.info("rejected expired token")
        raise AuthenticationError("Token has expired") from exc
    except jwt.InvalidAudienceError as exc:
        raise AuthenticationError("Invalid token audience") from exc
    except jwt.InvalidIssuerError as exc:
        raise AuthenticationError("Invalid token issuer") from exc
    except jwt.MissingRequiredClaimError as exc:
        raise AuthenticationError(f"Token missing required claim: {exc.claim}") from exc
    except jwt.InvalidTokenError as exc:
        logger.info("rejected malformed token", extra={"reason": type(exc).__name__})
        raise AuthenticationError("Invalid authentication token") from exc

    try:
        payload = TokenPayload.model_validate(raw)
    except ValidationError as exc:
        logger.info("rejected token with unexpected claim shape")
        raise AuthenticationError("Malformed token payload") from exc

    if payload.typ is not expected_type:
        raise AuthenticationError(
            f"Expected a {expected_type.value} token, received {payload.typ.value}"
        )

    return payload


# ---------------------------------------------------------------------- #
# FastAPI dependencies
# ---------------------------------------------------------------------- #
async def get_current_principal(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(bearer_scheme)
    ],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Principal:
    """Resolve the authenticated principal from the ``Authorization`` header."""
    if credentials is None or not credentials.credentials:
        raise AuthenticationError("Missing authentication credentials")
    if credentials.scheme.lower() != "bearer":
        raise AuthenticationError("Unsupported authorization scheme")

    payload = decode_token(
        credentials.credentials,
        expected_type=TokenType.ACCESS,
        settings=settings,
    )
    return Principal(
        subject=payload.sub,
        token_id=payload.jti,
        roles=payload.roles,
        scopes=payload.scopes,
        email=payload.email,
        tenant_id=payload.tenant_id,
        expires_at=payload.exp,
    )


CurrentPrincipal = Annotated[Principal, Depends(get_current_principal)]


class RequireRoles:
    """Dependency factory enforcing that the caller holds one of ``roles``."""

    def __init__(self, *roles: Role) -> None:
        if not roles:
            raise ValueError("at least one role is required")
        self.roles = set(roles)

    async def __call__(self, principal: CurrentPrincipal) -> Principal:
        if Role.ADMIN in principal.roles or self.roles & set(principal.roles):
            return principal
        logger.warning(
            "authorization denied",
            extra={
                "subject": principal.subject,
                "required_roles": sorted(str(r) for r in self.roles),
            },
        )
        raise AuthorizationError(
            "Requires one of roles: " + ", ".join(sorted(str(r) for r in self.roles))
        )


class RequireScopes:
    """Dependency factory enforcing that the caller holds all of ``scopes``."""

    def __init__(self, *scopes: str) -> None:
        if not scopes:
            raise ValueError("at least one scope is required")
        self.scopes = set(scopes)

    async def __call__(self, principal: CurrentPrincipal) -> Principal:
        missing = self.scopes - set(principal.scopes)
        if not missing:
            return principal
        raise AuthorizationError("Missing scopes: " + ", ".join(sorted(missing)))


__all__ = [
    "AuthenticationError",
    "AuthorizationError",
    "CurrentPrincipal",
    "Principal",
    "RequireRoles",
    "RequireScopes",
    "Role",
    "TokenPair",
    "TokenPayload",
    "TokenType",
    "bearer_scheme",
    "create_access_token",
    "create_refresh_token",
    "create_token_pair",
    "decode_token",
    "get_current_principal",
    "hash_password",
    "needs_rehash",
    "verify_password",
]