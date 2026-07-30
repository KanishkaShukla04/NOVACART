"""Tests for password hashing, JWT issuance and the authentication endpoints."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
import pytest

from tests.conftest import TEST_PASSWORD, TEST_USERNAME


class TestPasswordHashing:
    """Bcrypt hashing must be salted, verifiable and non-reversible."""

    def test_hash_is_not_plaintext(self) -> None:
        from app.auth.jwt_handler import hash_password

        digest = hash_password(TEST_PASSWORD)

        assert digest != TEST_PASSWORD
        assert digest.startswith("$2")

    def test_verification_round_trip(self) -> None:
        from app.auth.jwt_handler import hash_password, verify_password

        digest = hash_password(TEST_PASSWORD)

        assert verify_password(TEST_PASSWORD, digest) is True
        assert verify_password("wrong-password", digest) is False

    def test_hashes_are_salted(self) -> None:
        from app.auth.jwt_handler import hash_password

        assert hash_password(TEST_PASSWORD) != hash_password(TEST_PASSWORD)


class TestTokenLifecycle:
    """Access tokens must round-trip and carry the expected registered claims."""

    def test_access_token_round_trip(self, settings: Any) -> None:
        from app.auth.jwt_handler import TokenType, create_access_token, decode_token

        token = create_access_token(subject="usr-0001", settings=settings)
        claims = decode_token(token, expected_type=TokenType.ACCESS, settings=settings)

        assert claims.sub == "usr-0001"

    def test_token_carries_registered_claims(self, settings: Any) -> None:
        from app.auth.jwt_handler import create_access_token

        token = create_access_token(subject="usr-0001", settings=settings)
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY.get_secret_value(),
            algorithms=[settings.JWT_ALGORITHM],
            audience=settings.JWT_AUDIENCE,
            issuer=settings.JWT_ISSUER,
        )

        for claim in ("sub", "exp", "iat", "iss", "aud", "jti"):
            assert claim in payload

    def test_expiry_honours_configuration(self, settings: Any) -> None:
        from app.auth.jwt_handler import create_access_token

        token = create_access_token(subject="usr-0001", settings=settings)
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY.get_secret_value(),
            algorithms=[settings.JWT_ALGORITHM],
            audience=settings.JWT_AUDIENCE,
            issuer=settings.JWT_ISSUER,
        )

        expires_at = datetime.fromtimestamp(payload["exp"], tz=timezone.utc)
        expected = datetime.now(tz=timezone.utc) + timedelta(
            minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES
        )

        assert abs((expires_at - expected).total_seconds()) < 60

    def test_tampered_signature_is_rejected(self, settings: Any) -> None:
        from app.auth.jwt_handler import JWTError, TokenType, create_access_token, decode_token

        token = create_access_token(subject="usr-0001", settings=settings)
        tampered = f"{token[:-4]}beef"

        with pytest.raises(JWTError):
            decode_token(tampered, expected_type=TokenType.ACCESS, settings=settings)

    def test_expired_token_is_rejected(self, settings: Any) -> None:
        from app.auth.jwt_handler import JWTError, TokenType, decode_token

        now = int(time.time())
        expired = jwt.encode(
            {
                "sub": "usr-0001",
                "jti": "expired-token",
                "typ": "access",
                "iat": now - 7_200,
                "nbf": now - 7_200,
                "exp": now - 3_600,
                "iss": settings.JWT_ISSUER,
                "aud": settings.JWT_AUDIENCE,
            },
            settings.JWT_SECRET_KEY.get_secret_value(),
            algorithm=settings.JWT_ALGORITHM,
        )

        with pytest.raises(JWTError):
            decode_token(expired, expected_type=TokenType.ACCESS, settings=settings)

    def test_refresh_token_rejected_where_access_expected(self, settings: Any) -> None:
        from app.auth.jwt_handler import (
            JWTError,
            TokenType,
            create_refresh_token,
            decode_token,
        )

        refresh = create_refresh_token(subject="usr-0001", settings=settings)

        with pytest.raises(JWTError):
            decode_token(refresh, expected_type=TokenType.ACCESS, settings=settings)

    def test_garbage_token_is_rejected(self, settings: Any) -> None:
        from app.auth.jwt_handler import JWTError, TokenType, decode_token

        with pytest.raises(JWTError):
            decode_token("not-a-jwt", expected_type=TokenType.ACCESS, settings=settings)


class TestAuthenticateUser:
    """The seeded user is the only credential accepted."""

    def test_seeded_user_authenticates(self) -> None:
        from app.auth.dependencies import authenticate_user

        assert authenticate_user(TEST_USERNAME, TEST_PASSWORD) is not None

    def test_wrong_password_rejected(self) -> None:
        from app.auth.dependencies import authenticate_user

        assert authenticate_user(TEST_USERNAME, "hunter2") is None

    def test_unknown_user_rejected(self) -> None:
        from app.auth.dependencies import authenticate_user

        assert authenticate_user("nobody", TEST_PASSWORD) is None


class TestLoginEndpoint:
    """``POST /auth/login`` follows the OAuth2 password flow."""

    def test_successful_login(self, client: Any, settings: Any) -> None:
        response = client.post(
            f"{settings.API_V1_PREFIX}/auth/login",
            data={"username": TEST_USERNAME, "password": TEST_PASSWORD},
        )

        assert response.status_code == 200
        payload = response.json()
        assert payload["token_type"].lower() == "bearer"
        assert payload["access_token"]

    def test_expires_in_is_reported(self, client: Any, settings: Any) -> None:
        payload = client.post(
            f"{settings.API_V1_PREFIX}/auth/login",
            data={"username": TEST_USERNAME, "password": TEST_PASSWORD},
        ).json()

        assert payload["expires_in"] == settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60

    @pytest.mark.parametrize(
        ("username", "password"),
        [
            (TEST_USERNAME, "wrong-password"),
            ("intruder", TEST_PASSWORD),
            ("intruder", "wrong-password"),
        ],
    )
    def test_bad_credentials_return_401(
        self, client: Any, settings: Any, username: str, password: str
    ) -> None:
        response = client.post(
            f"{settings.API_V1_PREFIX}/auth/login",
            data={"username": username, "password": password},
        )

        assert response.status_code == 401

    def test_missing_fields_return_422(self, client: Any, settings: Any) -> None:
        response = client.post(f"{settings.API_V1_PREFIX}/auth/login", data={})

        assert response.status_code == 422

    def test_response_never_leaks_password_hash(self, client: Any, settings: Any) -> None:
        body = client.post(
            f"{settings.API_V1_PREFIX}/auth/login",
            data={"username": TEST_USERNAME, "password": TEST_PASSWORD},
        ).text

        assert "$2b$" not in body
        assert TEST_PASSWORD not in body


class TestProtectedRoutes:
    """Bearer authentication is enforced on protected endpoints."""

    def test_me_requires_token(self, client: Any, settings: Any) -> None:
        assert client.get(f"{settings.API_V1_PREFIX}/auth/me").status_code == 401

    def test_me_returns_current_user(
        self, client: Any, settings: Any, auth_headers: dict[str, str]
    ) -> None:
        response = client.get(f"{settings.API_V1_PREFIX}/auth/me", headers=auth_headers)

        assert response.status_code == 200
        assert response.json()["username"] == TEST_USERNAME

    def test_malformed_bearer_header_rejected(self, client: Any, settings: Any) -> None:
        response = client.get(
            f"{settings.API_V1_PREFIX}/auth/me", headers={"Authorization": "Bearer garbage"}
        )

        assert response.status_code == 401

    def test_missing_scheme_rejected(
        self, client: Any, settings: Any, access_token: str
    ) -> None:
        response = client.get(
            f"{settings.API_V1_PREFIX}/auth/me", headers={"Authorization": access_token}
        )

        assert response.status_code == 401

    def test_refresh_issues_new_access_token(self, client: Any, settings: Any) -> None:
        login = client.post(
            f"{settings.API_V1_PREFIX}/auth/login",
            data={"username": TEST_USERNAME, "password": TEST_PASSWORD},
        ).json()

        if "refresh_token" not in login:
            pytest.skip("refresh tokens are not issued by the login flow")

        response = client.post(
            f"{settings.API_V1_PREFIX}/auth/refresh",
            json={"refresh_token": login["refresh_token"]},
        )

        assert response.status_code == 200
        assert response.json()["access_token"]