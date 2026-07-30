"""Tests for the health and readiness endpoints."""

from __future__ import annotations

from typing import Any

import pytest


class TestHealthEndpoint:
    """The primary liveness contract consumed by orchestrators."""

    def test_returns_exact_contract(self, client: Any, settings: Any) -> None:
        response = client.get(f"{settings.API_V1_PREFIX}/health")

        assert response.status_code == 200
        assert response.json() == {"status": "healthy", "version": "1.0.0"}

    def test_version_matches_settings(self, client: Any, settings: Any) -> None:
        payload = client.get(f"{settings.API_V1_PREFIX}/health").json()

        assert payload["version"] == settings.APP_VERSION

    def test_unversioned_alias_is_available(self, client: Any) -> None:
        response = client.get("/health")

        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

    def test_requires_no_authentication(self, client: Any, settings: Any) -> None:
        response = client.get(f"{settings.API_V1_PREFIX}/health")

        assert response.status_code != 401

    def test_content_type_is_json(self, client: Any, settings: Any) -> None:
        response = client.get(f"{settings.API_V1_PREFIX}/health")

        assert response.headers["content-type"].startswith("application/json")

    def test_emits_correlation_header(self, client: Any, settings: Any) -> None:
        response = client.get(f"{settings.API_V1_PREFIX}/health")

        assert response.headers.get("X-Request-ID")

    def test_rejects_post(self, client: Any, settings: Any) -> None:
        response = client.post(f"{settings.API_V1_PREFIX}/health")

        assert response.status_code == 405


class TestProbes:
    """Kubernetes-style liveness and readiness probes."""

    def test_liveness_probe(self, client: Any, settings: Any) -> None:
        response = client.get(f"{settings.API_V1_PREFIX}/health/live")

        assert response.status_code == 200

    def test_readiness_probe_reports_components(self, client: Any, settings: Any) -> None:
        response = client.get(f"{settings.API_V1_PREFIX}/health/ready")

        assert response.status_code in (200, 503)
        payload = response.json()
        assert "status" in payload or "error" in payload

    def test_info_endpoint_exposes_build_metadata(self, client: Any, settings: Any) -> None:
        response = client.get(f"{settings.API_V1_PREFIX}/health/info")

        assert response.status_code == 200
        payload = response.json()
        assert payload.get("version") == settings.APP_VERSION


class TestErrorEnvelope:
    """Unknown routes return the uniform error envelope."""

    def test_unknown_route_returns_404(self, client: Any, settings: Any) -> None:
        response = client.get(f"{settings.API_V1_PREFIX}/health/does-not-exist")

        assert response.status_code == 404

    def test_error_body_is_structured(self, client: Any) -> None:
        payload = client.get("/definitely-not-a-route").json()

        assert "error" in payload or "detail" in payload


@pytest.mark.parametrize("path", ["/health", "/api/v1/health"])
def test_health_paths_agree(client: Any, path: str) -> None:
    assert client.get(path).json()["status"] == "healthy"