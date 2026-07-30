"""Health, readiness and liveness endpoints for NovaCart Intelligence."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/health", tags=["Health"])

_PROCESS_STARTED_AT: float = time.monotonic()


class HealthResponse(BaseModel):
    """Canonical health payload."""

    status: Literal["healthy"] = "healthy"
    version: str

    model_config = {
        "json_schema_extra": {
            "examples": [{"status": "healthy", "version": "1.0.0"}]
        }
    }


class ComponentStatus(BaseModel):
    """Result of probing a single downstream dependency."""

    name: str
    status: Literal["up", "down", "degraded"]
    latency_ms: float | None = None
    detail: str | None = None


class ReadinessResponse(BaseModel):
    """Aggregated dependency readiness payload."""

    status: Literal["ready", "not_ready"]
    version: str
    environment: str
    checked_at: datetime
    uptime_seconds: float
    components: list[ComponentStatus] = Field(default_factory=list)


class LivenessResponse(BaseModel):
    """Minimal liveness payload for container orchestrators."""

    status: Literal["alive"] = "alive"
    uptime_seconds: float


def _uptime_seconds() -> float:
    return round(time.monotonic() - _PROCESS_STARTED_AT, 3)


def _probe_vector_store(settings: Settings) -> ComponentStatus:
    started = time.perf_counter()
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(settings.CHROMA_PERSIST_DIRECTORY))
        client.heartbeat()
        collections = {collection.name for collection in client.list_collections()}
        elapsed = round((time.perf_counter() - started) * 1000, 2)
        if settings.CHROMA_COLLECTION_NAME not in collections:
            return ComponentStatus(
                name="chromadb",
                status="degraded",
                latency_ms=elapsed,
                detail=f"collection '{settings.CHROMA_COLLECTION_NAME}' not initialised",
            )
        return ComponentStatus(name="chromadb", status="up", latency_ms=elapsed)
    except Exception as exc:  # noqa: BLE001 - health probes must never raise
        logger.warning("vector store probe failed", extra={"error": str(exc)})
        return ComponentStatus(
            name="chromadb",
            status="down",
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            detail=type(exc).__name__,
        )


def _probe_embeddings(settings: Settings) -> ComponentStatus:
    started = time.perf_counter()
    try:
        from sentence_transformers import SentenceTransformer

        SentenceTransformer(
            settings.EMBEDDING_MODEL_NAME,
            device=settings.EMBEDDING_DEVICE,
        )
        return ComponentStatus(
            name="embeddings",
            status="up",
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("embedding model probe failed", extra={"error": str(exc)})
        return ComponentStatus(
            name="embeddings",
            status="down",
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            detail=type(exc).__name__,
        )


def _probe_llm(settings: Settings) -> ComponentStatus:
    if not settings.GOOGLE_API_KEY.get_secret_value():
        return ComponentStatus(
            name="gemini", status="down", detail="GOOGLE_API_KEY not configured"
        )
    return ComponentStatus(
        name="gemini", status="up", detail=f"model={settings.GEMINI_MODEL}"
    )


@router.get(
    "",
    response_model=HealthResponse,
    response_model_exclude_none=True,
    status_code=status.HTTP_200_OK,
    summary="Service health",
    description="Lightweight health probe returning the service status and version.",
)
async def health(
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    return HealthResponse(status="healthy", version=settings.APP_VERSION)


@router.get(
    "/live",
    response_model=LivenessResponse,
    status_code=status.HTTP_200_OK,
    summary="Liveness probe",
)
async def liveness() -> LivenessResponse:
    return LivenessResponse(status="alive", uptime_seconds=_uptime_seconds())


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    status_code=status.HTTP_200_OK,
    summary="Readiness probe",
    description="Probes ChromaDB, the embedding model and the Gemini configuration.",
    responses={503: {"model": ReadinessResponse, "description": "One or more dependencies unavailable"}},
)
async def readiness(
    response: Response,
    settings: Annotated[Settings, Depends(get_settings)],
) -> ReadinessResponse:
    components = [
        _probe_vector_store(settings),
        _probe_embeddings(settings),
        _probe_llm(settings),
    ]
    ready = all(component.status != "down" for component in components)
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        logger.error(
            "readiness check failed",
            extra={
                "failing_components": [c.name for c in components if c.status == "down"]
            },
        )

    return ReadinessResponse(
        status="ready" if ready else "not_ready",
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        checked_at=datetime.now(tz=timezone.utc),
        uptime_seconds=_uptime_seconds(),
        components=components,
    )


@router.get(
    "/info",
    status_code=status.HTTP_200_OK,
    summary="Non-sensitive runtime configuration",
)
async def info(
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT,
        "api_prefix": settings.API_V1_PREFIX,
        "llm": {
            "provider": "google-gemini",
            "model": settings.GEMINI_MODEL,
            "temperature": settings.GEMINI_TEMPERATURE,
            "max_output_tokens": settings.GEMINI_MAX_OUTPUT_TOKENS,
        },
        "retrieval": {
            "embedding_model": settings.EMBEDDING_MODEL_NAME,
            "collection": settings.CHROMA_COLLECTION_NAME,
            "distance_function": settings.CHROMA_DISTANCE_FUNCTION,
            "top_k": settings.RETRIEVER_TOP_K,
            "chunk_size": settings.CHUNK_SIZE,
            "chunk_overlap": settings.CHUNK_OVERLAP,
        },
        "uptime_seconds": _uptime_seconds(),
    }


__all__ = [
    "ComponentStatus",
    "HealthResponse",
    "LivenessResponse",
    "ReadinessResponse",
    "router",
]