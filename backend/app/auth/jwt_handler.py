"""JWT issuance, verification and password hashing for NovaCart Intelligence.

Token lifetimes, signing algorithm, issuer and audience are all driven by
``app.core.config.Settings`` and therefore configurable via ``.env``.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import Any, Final

import jwt
from passlib.context import CryptContext
from pydantic import BaseModel, Field, ValidationError

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_pwd_context: Final[CryptContext] = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto",
    bcrypt__rounds=get_settings().PASSWORD_BCRYPT_ROUNDS,
)


class TokenType(StrEnum):
    """Discriminator embedded in the ``typ`` claim of every token."""

    ACCESS = "access"
    REFRESH = "refresh"


class JWTError(Exception):
    """Raised when a token cannot be decoded or fails validation."""

    def __init__(self, message: str, *, reason: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.reason = reason or message


class TokenClaims(BaseModel):
    """Validated representation of a decoded token payload."""

    sub: str
    jti: str
    typ: TokenType
    iat: datetime
    exp: datetime
    nbf: datetime | None = None
    iss: str | None = None
    aud: str | None = None
    username: str | None = None
    email: str | None = None
    roles: list[str] = Field(default_factory=list)
    scopes: list[str] = Field(default_factory=list)

    model_config = {"extra": "allow"}


class TokenBundle(BaseModel):
    """Access + refresh token pair with TTL metadata."""

    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


# ---------------------------------------------------------------------- #
# Password hashing
# ---------------------------------------------------------------------- #
def hash_password(password: str) -> str:
    """Return a bcrypt hash for ``password``."""
    if not password:
        raise ValueError("password must not be empty")
    return _pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Constant-time comparison of ``plain_password`` against a bcrypt hash."""
    try:
        return _pwd_context.verify(plain_password, hashed_password)
    except (ValueError, TypeError):
        logger.warning("password verification attempted against a malformed hash")
        return False


def needs_rehash(hashed_password: str) -> bool:
    """Report whether a stored hash was produced with outdated parameters."""
    try:
        return _pwd_context.needs_update(hashed_password)
    except (ValueError, TypeError):
        return True


# ---------------------------------------------------------------------- #
# Token creation
# ---------------------------------------------------------------------- #
def _encode(
    *,
    subject: str,
    token_type: TokenType,
    expires_delta: timedelta,
    claims: dict[str, Any] | None,
    settings: Settings,
) -> str:
    now = datetime.now(tz=timezone.utc)
    payload: dict[str, Any] = {
        "sub": subject,
        "jti": uuid.uuid4().hex,
        "typ": token_type.value,
        "iat": now,
        "nbf": now,
        "exp": now + expires_delta,
        "iss": settings.JWT_ISSUER,
        "aud": settings.JWT_AUDIENCE,
    }
    for key, value in (claims or {}).items():
        if key not in payload:
            payload[key] = value

    return jwt.encode(
        payload,
        settings.JWT_SECRET_KEY.get_secret_value(),
        algorithm=settings.JWT_ALGORITHM,
    )


def create_access_token(
    subject: str,
    *,
    username: str | None = None,
    email: str | None = None,
    roles: list[str] | None = None,
    scopes: list[str] | None = None,
    expires_delta: timedelta | None = None,
    extra_claims: dict[str, Any] | None = None,
    settings: Settings | None = None,
) -> str:
    """Issue a short-lived access token. TTL defaults to ``ACCESS_TOKEN_EXPIRE_MINUTES``."""
    cfg = settings or get_settings()
    claims: dict[str, Any] = {
        "roles": list(roles or []),
        "scopes": list(scopes or []),
    }
    if username:
        claims["username"] = username
    if email:
        claims["email"] = email
    if extra_claims:
        claims.update(extra_claims)

    return _encode(
        subject=subject,
        token_type=TokenType.ACCESS,
        expires_delta=expires_delta or timedelta(minutes=cfg.ACCESS_TOKEN_EXPIRE_MINUTES),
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
    """Issue a long-lived refresh token. TTL defaults to ``REFRESH_TOKEN_EXPIRE_MINUTES``."""
    cfg = settings or get_settings()
    return _encode(
        subject=subject,
        token_type=TokenType.REFRESH,
        expires_delta=expires_delta or timedelta(minutes=cfg.REFRESH_TOKEN_EXPIRE_MINUTES),
        claims=extra_claims,
        settings=cfg,
    )


def create_token_bundle(
    subject: str,
    *,
    username: str | None = None,
    email: str | None = None,
    roles: list[str] | None = None,
    scopes: list[str] | None = None,
    settings: Settings | None = None,
) -> TokenBundle:
    """Issue a matched access/refresh pair for ``subject``."""
    cfg = settings or get_settings()
    return TokenBundle(
        access_token=create_access_token(
            subject,
            username=username,
            email=email,
            roles=roles,
            scopes=scopes,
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
) -> TokenClaims:
    """Decode and fully validate ``token``.

    Raises :class:`JWTError` when the signature, registered claims, expiry or
    token type do not validate.
    """
    cfg = settings or get_settings()
    if not token or token.count(".") != 2:
        raise JWTError("Malformed authentication token", reason="malformed")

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
        raise JWTError("Token has expired", reason="expired") from exc
    except jwt.InvalidAudienceError as exc:
        raise JWTError("Invalid token audience", reason="invalid_audience") from exc
    except jwt.InvalidIssuerError as exc:
        raise JWTError("Invalid token issuer", reason="invalid_issuer") from exc
    except jwt.MissingRequiredClaimError as exc:
        raise JWTError(f"Token missing required claim: {exc.claim}", reason="missing_claim") from exc
    except jwt.InvalidSignatureError as exc:
        raise JWTError("Invalid token signature", reason="invalid_signature") from exc
    except jwt.InvalidTokenError as exc:
        raise JWTError("Invalid authentication token", reason=type(exc).__name__) from exc

    try:
        claims = TokenClaims.model_validate(raw)
    except ValidationError as exc:
        raise JWTError("Malformed token payload", reason="invalid_payload") from exc

    if claims.typ is not expected_type:
        raise JWTError(
            f"Expected a {expected_type.value} token but received {claims.typ.value}",
            reason="wrong_token_type",
        )

    return claims


def get_token_expiry(token: str, *, settings: Settings | None = None) -> datetime:
    """Return the expiry timestamp of ``token`` without enforcing its type."""
    cfg = settings or get_settings()
    raw = jwt.decode(
        token,
        cfg.JWT_SECRET_KEY.get_secret_value(),
        algorithms=[cfg.JWT_ALGORITHM],
        audience=cfg.JWT_AUDIENCE,
        issuer=cfg.JWT_ISSUER,
        options={"verify_exp": False},
    )
    return datetime.fromtimestamp(raw["exp"], tz=timezone.utc)


__all__ = [
    "JWTError",
    "TokenBundle",
    "TokenClaims",
    "TokenType",
    "create_access_token",
    "create_refresh_token",
    "create_token_bundle",
    "decode_token",
    "get_token_expiry",
    "hash_password",
    "needs_rehash",
    "verify_password",
]