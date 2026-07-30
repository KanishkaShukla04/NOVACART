"""Outbound API response models for NovaCart Intelligence."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Any, Generic, Literal, Self, TypeVar

from pydantic import (
    ConfigDict,
    EmailStr,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
    computed_field,
    field_serializer,
    field_validator,
    model_validator,
)

from app.models.document_models import (
    DocumentId,
    DocumentMetadata,
    DocumentType,
    IngestionStatus,
    NovaCartModel,
)

T = TypeVar("T")


def _utc_now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


class AnswerConfidence(StrEnum):
    """Qualitative confidence band for a generated answer."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class FinishReason(StrEnum):
    """Why generation terminated."""

    STOP = "stop"
    MAX_TOKENS = "max_tokens"
    SAFETY = "safety"
    ERROR = "error"


class TimestampedModel(NovaCartModel):
    """Base for responses carrying a UTC generation timestamp."""

    generated_at: datetime = Field(default_factory=_utc_now)

    @field_serializer("generated_at")
    def _serialize_generated_at(self, value: datetime) -> str:
        return value.astimezone(timezone.utc).isoformat(timespec="milliseconds")


class HealthResponse(NovaCartModel):
    """Canonical health payload returned by ``GET /health``."""

    status: Literal["healthy"] = "healthy"
    version: Annotated[str, Field(pattern=r"^\d+\.\d+\.\d+$", examples=["1.0.0"])] = "1.0.0"

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        json_schema_extra={"examples": [{"status": "healthy", "version": "1.0.0"}]},
    )


class ComponentHealth(NovaCartModel):
    """Health of a single downstream dependency."""

    name: Annotated[str, Field(min_length=1, max_length=64)]
    status: Literal["up", "down", "degraded"]
    latency_ms: NonNegativeFloat | None = None
    detail: Annotated[str | None, Field(default=None, max_length=512)] = None


class ReadinessResponse(TimestampedModel):
    """Aggregated dependency readiness payload."""

    status: Literal["ready", "not_ready"]
    version: str
    environment: str
    uptime_seconds: NonNegativeFloat
    components: Annotated[list[ComponentHealth], Field(default_factory=list, max_length=32)] 

    @model_validator(mode="after")
    def _validate_status(self) -> Self:
        expected = "ready" if all(c.status != "down" for c in self.components) else "not_ready"
        if self.status != expected:
            raise ValueError(f"status must be '{expected}' given component states")
        return self


class EvidenceItem(NovaCartModel):
    """A retrieved source passage supporting a generated answer."""

    chunk_id: Annotated[str, Field(min_length=1, max_length=160)]
    document_id: DocumentId
    title: Annotated[str, Field(min_length=1, max_length=512)]
    snippet: Annotated[str, Field(min_length=1, max_length=2_000)]
    score: Annotated[float, Field(ge=0.0, le=1.0)]
    rank: PositiveInt = 1
    document_type: DocumentType = DocumentType.OTHER
    source_uri: Annotated[str | None, Field(default=None, max_length=2_048)] = None
    page: PositiveInt | None = None
    sku: Annotated[str | None, Field(default=None, max_length=64)] = None
    highlighted_terms: Annotated[list[str], Field(default_factory=list, max_length=25)] 

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        json_schema_extra={
            "examples": [
                {
                    "chunk_id": "prod-8842::0003",
                    "document_id": "prod-8842",
                    "title": "NovaCart Aurora Wireless Headphones",
                    "snippet": "Active noise cancellation with up to 42 hours of playback...",
                    "score": 0.9134,
                    "rank": 1,
                    "document_type": "product",
                    "sku": "NC-AUR-BLK-01",
                }
            ]
        },
    )

    @field_validator("snippet", mode="after")
    @classmethod
    def _validate_snippet(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("snippet must contain visible characters")
        return value

    @field_validator("score", mode="after")
    @classmethod
    def _round_score(cls, value: float) -> float:
        return round(value, 6)

    @field_validator("highlighted_terms", mode="after")
    @classmethod
    def _dedupe_terms(cls, value: list[str]) -> list[str]:
        seen: dict[str, None] = {}
        for term in value:
            cleaned = term.strip()
            if cleaned:
                seen.setdefault(cleaned, None)
        return list(seen)

    @classmethod
    def from_metadata(
        cls,
        *,
        chunk_id: str,
        content: str,
        metadata: DocumentMetadata,
        score: float,
        rank: int = 1,
        snippet_length: int = 400,
    ) -> EvidenceItem:
        """Build an evidence item from a retrieved chunk and its metadata."""
        snippet = content.strip()
        if len(snippet) > snippet_length:
            snippet = snippet[: snippet_length - 1].rstrip() + "…"
        return cls(
            chunk_id=chunk_id,
            document_id=metadata.document_id,
            title=metadata.title,
            snippet=snippet,
            score=score,
            rank=rank,
            document_type=metadata.document_type,
            source_uri=metadata.source_uri,
            sku=metadata.sku,
        )


class TokenUsage(NovaCartModel):
    """Token accounting for a single model invocation."""

    prompt_tokens: NonNegativeInt = 0
    completion_tokens: NonNegativeInt = 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ChatResponse(TimestampedModel):
    """Answer produced by the retrieval-augmented generation pipeline."""

    message_id: Annotated[str, Field(default_factory=lambda: _new_id("msg"), max_length=64)]
    session_id: Annotated[str | None, Field(default=None, max_length=64)] = None
    request_id: Annotated[str | None, Field(default=None, max_length=64)] = None
    answer: Annotated[str, Field(min_length=1, max_length=32_000)]
    evidence: Annotated[list[EvidenceItem], Field(default_factory=list, max_length=50)] 
    confidence: AnswerConfidence = AnswerConfidence.MEDIUM
    finish_reason: FinishReason = FinishReason.STOP
    model: Annotated[str, Field(min_length=1, max_length=128)] = "gemini-1.5-flash"
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: NonNegativeFloat = 0.0
    retrieved_count: NonNegativeInt = 0
    grounded: bool = True
    follow_up_questions: Annotated[list[str], Field(default_factory=list, max_length=5)] 

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        json_schema_extra={
            "examples": [
                {
                    "message_id": "msg-7c1de9f0a4b23e11",
                    "session_id": "sess-9f2c41ab",
                    "answer": "The Aurora ANC model offers the longest battery life under $300, at 42 hours.",
                    "confidence": "high",
                    "model": "gemini-1.5-flash",
                    "retrieved_count": 5,
                    "grounded": True,
                }
            ]
        },
    )

    @field_validator("answer", mode="after")
    @classmethod
    def _validate_answer(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("answer must contain visible characters")
        return value

    @model_validator(mode="after")
    def _validate_grounding(self) -> Self:
        if self.evidence:
            ranks = [item.rank for item in self.evidence]
            if len(set(ranks)) != len(ranks):
                raise ValueError("evidence ranks must be unique")
        if self.grounded and not self.evidence:
            raise ValueError("grounded responses must include at least one evidence item")
        if not self.evidence and self.confidence is AnswerConfidence.HIGH:
            raise ValueError("confidence cannot be 'high' without supporting evidence")
        if self.retrieved_count < len(self.evidence):
            raise ValueError("retrieved_count must be at least the number of evidence items")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def evidence_count(self) -> int:
        return len(self.evidence)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def top_score(self) -> float | None:
        return max((item.score for item in self.evidence), default=None)


class SearchResultItem(NovaCartModel):
    """A single semantic search hit."""

    chunk_id: Annotated[str, Field(min_length=1, max_length=160)]
    document_id: DocumentId
    score: Annotated[float, Field(ge=0.0, le=1.0)]
    rank: PositiveInt
    content: Annotated[str | None, Field(default=None, max_length=32_000)] = None
    metadata: DocumentMetadata


class SearchResponse(TimestampedModel):
    """Envelope for semantic search results."""

    query: Annotated[str, Field(min_length=1, max_length=1_000)]
    results: Annotated[list[SearchResultItem], Field(default_factory=list, max_length=100)] 
    total_matches: NonNegativeInt = 0
    latency_ms: NonNegativeFloat = 0.0

    @model_validator(mode="after")
    def _validate_totals(self) -> Self:
        if self.total_matches < len(self.results):
            raise ValueError("total_matches must be at least the number of returned results")
        return self


class LoginResponse(NovaCartModel):
    """Token bundle returned on successful authentication."""

    access_token: Annotated[str, Field(min_length=20, max_length=4_096)]
    refresh_token: Annotated[str, Field(min_length=20, max_length=4_096)]
    token_type: Literal["bearer"] = "bearer"
    expires_in: Annotated[int, Field(gt=0, le=86_400, description="Access token TTL in seconds.")]
    issued_at: datetime = Field(default_factory=_utc_now)
    subject: Annotated[str, Field(min_length=1, max_length=128)]
    email: EmailStr
    roles: Annotated[list[str], Field(default_factory=list, max_length=16)] 
    scopes: Annotated[list[str], Field(default_factory=list, max_length=64)] 
    tenant_id: Annotated[str | None, Field(default=None, max_length=64)] = None

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        json_schema_extra={
            "examples": [
                {
                    "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
                    "refresh_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
                    "token_type": "bearer",
                    "expires_in": 1800,
                    "subject": "usr-1041",
                    "email": "analyst@novacart.io",
                    "roles": ["analyst"],
                }
            ]
        },
    )

    @field_validator("access_token", "refresh_token", mode="after")
    @classmethod
    def _validate_jwt_shape(cls, value: str) -> str:
        if value.count(".") != 2 or any(not part for part in value.split(".")):
            raise ValueError("token must be a well-formed JWT with three non-empty segments")
        return value

    @field_validator("roles", "scopes", mode="after")
    @classmethod
    def _dedupe(cls, value: list[str]) -> list[str]:
        return sorted({item.strip().lower() for item in value if item.strip()})

    @computed_field  # type: ignore[prop-decorator]
    @property
    def expires_at(self) -> datetime:
        from datetime import timedelta

        return self.issued_at + timedelta(seconds=self.expires_in)

    @field_serializer("issued_at")
    def _serialize_issued_at(self, value: datetime) -> str:
        return value.astimezone(timezone.utc).isoformat(timespec="milliseconds")


class IngestionResult(NovaCartModel):
    """Outcome of ingesting one document."""

    document_id: DocumentId
    status: IngestionStatus
    chunks_created: NonNegativeInt = 0
    error: Annotated[str | None, Field(default=None, max_length=1_000)] = None

    @model_validator(mode="after")
    def _validate_error_state(self) -> Self:
        if self.status is IngestionStatus.FAILED and not self.error:
            raise ValueError("error is required when status is 'failed'")
        if self.status is IngestionStatus.INDEXED and self.chunks_created == 0:
            raise ValueError("indexed documents must have at least one chunk")
        return self


class IngestionResponse(TimestampedModel):
    """Envelope summarizing a (bulk) ingestion run."""

    results: Annotated[list[IngestionResult], Field(min_length=1, max_length=500)]
    latency_ms: NonNegativeFloat = 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def succeeded(self) -> int:
        return sum(1 for r in self.results if r.status is IngestionStatus.INDEXED)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.status is IngestionStatus.FAILED)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_chunks(self) -> int:
        return sum(r.chunks_created for r in self.results)


class ErrorDetail(NovaCartModel):
    """Machine-readable description of a failure."""

    code: Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")]
    message: Annotated[str, Field(min_length=1, max_length=2_000)]
    field: Annotated[str | None, Field(default=None, max_length=256)] = None
    request_id: Annotated[str | None, Field(default=None, max_length=64)] = None
    path: Annotated[str | None, Field(default=None, max_length=2_048)] = None
    details: Annotated[list[dict[str, Any]], Field(default_factory=list, max_length=100)] 


class ErrorResponse(TimestampedModel):
    """Standard error envelope for every non-2xx response."""

    error: ErrorDetail

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "error": {
                        "code": "validation_error",
                        "message": "Request payload failed validation",
                        "field": "query",
                    }
                }
            ]
        },
    )


class PageMeta(NovaCartModel):
    """Pagination metadata."""

    page: PositiveInt
    page_size: Annotated[int, Field(ge=1, le=200)]
    total_items: NonNegativeInt

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_pages(self) -> int:
        return max(1, -(-self.total_items // self.page_size))

    @computed_field  # type: ignore[prop-decorator]
    @property
    def has_next(self) -> bool:
        return self.page * self.page_size < self.total_items


class PaginatedResponse(TimestampedModel, Generic[T]):
    """Generic paginated collection envelope."""

    items: list[T] = Field(default_factory=list)
    meta: PageMeta

    @model_validator(mode="after")
    def _validate_page_window(self) -> Self:
        if len(self.items) > self.meta.page_size:
            raise ValueError("items must not exceed page_size")
        return self


class AcknowledgementResponse(TimestampedModel):
    """Generic success acknowledgement for write operations."""

    success: bool = True
    message: Annotated[str, Field(min_length=1, max_length=500)] = "Operation completed"
    resource_id: Annotated[str | None, Field(default=None, max_length=128)] = None


__all__ = [
    "AcknowledgementResponse",
    "AnswerConfidence",
    "ChatResponse",
    "ComponentHealth",
    "ErrorDetail",
    "ErrorResponse",
    "EvidenceItem",
    "FinishReason",
    "HealthResponse",
    "IngestionResponse",
    "IngestionResult",
    "LoginResponse",
    "PageMeta",
    "PaginatedResponse",
    "ReadinessResponse",
    "SearchResponse",
    "SearchResultItem",
    "TimestampedModel",
    "TokenUsage",
]