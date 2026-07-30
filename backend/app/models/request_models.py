"""Inbound API request models for NovaCart Intelligence."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Annotated, Any, Self

from pydantic import (
    ConfigDict,
    EmailStr,
    Field,
    NonNegativeInt,
    PositiveInt,
    SecretStr,
    field_validator,
    model_validator,
)

from app.models.document_models import (
    DocumentMetadata,
    DocumentType,
    Language,
    NovaCartModel,
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"[ \t]{3,}")
_PASSWORD_RULES = (
    (re.compile(r"[A-Z]"), "an uppercase letter"),
    (re.compile(r"[a-z]"), "a lowercase letter"),
    (re.compile(r"\d"), "a digit"),
    (re.compile(r"[^A-Za-z0-9]"), "a special character"),
)


class MessageRole(StrEnum):
    """Speaker of a single conversation turn."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ResponseMode(StrEnum):
    """Requested generation strategy."""

    CONCISE = "concise"
    DETAILED = "detailed"
    BULLET = "bullet"
    JSON = "json"


def _sanitize_text(value: str) -> str:
    """Strip control characters and collapse runaway whitespace."""
    cleaned = _CONTROL_CHARS_RE.sub("", value)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


class ChatMessage(NovaCartModel):
    """A single prior turn supplied as conversation context."""

    role: MessageRole
    content: Annotated[str, Field(min_length=1, max_length=8_000)]

    @field_validator("content", mode="after")
    @classmethod
    def _clean(cls, value: str) -> str:
        cleaned = _sanitize_text(value)
        if not cleaned:
            raise ValueError("content must contain visible characters")
        return cleaned


class RetrievalFilters(NovaCartModel):
    """Optional metadata filters narrowing the retrieval search space."""

    document_types: Annotated[
        list[DocumentType] | None, Field(default=None, max_length=10)
    ] = None
    categories: Annotated[list[str] | None, Field(default=None, max_length=20)] = None
    brands: Annotated[list[str] | None, Field(default=None, max_length=20)] = None
    skus: Annotated[list[str] | None, Field(default=None, max_length=50)] = None
    tags: Annotated[list[str] | None, Field(default=None, max_length=20)] = None
    language: Language | None = None
    min_price: Annotated[float | None, Field(default=None, ge=0, le=1_000_000)] = None
    max_price: Annotated[float | None, Field(default=None, ge=0, le=1_000_000)] = None
    min_rating: Annotated[float | None, Field(default=None, ge=0, le=5)] = None
    in_stock_only: bool = False

    @field_validator("categories", "brands", "skus", "tags", mode="after")
    @classmethod
    def _normalize(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        deduped = {item.strip().lower() for item in value if item.strip()}
        if not deduped:
            return None
        return sorted(deduped)

    @model_validator(mode="after")
    def _validate_price_range(self) -> Self:
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError("min_price must not exceed max_price")
        return self

    def to_chroma_where(self) -> dict[str, Any] | None:
        """Translate to a ChromaDB ``where`` clause, or ``None`` if unfiltered."""
        clauses: list[dict[str, Any]] = []
        if self.document_types:
            clauses.append({"document_type": {"$in": [str(t) for t in self.document_types]}})
        if self.categories:
            clauses.append({"category": {"$in": self.categories}})
        if self.brands:
            clauses.append({"brand": {"$in": self.brands}})
        if self.skus:
            clauses.append({"sku": {"$in": self.skus}})
        if self.language:
            clauses.append({"language": str(self.language)})
        if self.min_price is not None:
            clauses.append({"price": {"$gte": self.min_price}})
        if self.max_price is not None:
            clauses.append({"price": {"$lte": self.max_price}})
        if self.min_rating is not None:
            clauses.append({"rating": {"$gte": self.min_rating}})
        if self.in_stock_only:
            clauses.append({"in_stock": True})

        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class ChatRequest(NovaCartModel):
    """Payload for a retrieval-augmented conversational query."""

    query: Annotated[
        str,
        Field(
            min_length=3,
            max_length=4_000,
            description="Natural-language question from the end user.",
        ),
    ]
    session_id: Annotated[
        str | None,
        Field(default=None, min_length=8, max_length=64, pattern=r"^[A-Za-z0-9._-]+$"),
    ] = None
    history: Annotated[list[ChatMessage], Field(default_factory=list, max_length=20)] 
    filters: RetrievalFilters | None = None
    top_k: Annotated[int, Field(default=5, ge=1, le=50)] = 5
    score_threshold: Annotated[float, Field(default=0.25, ge=0.0, le=1.0)] = 0.25
    temperature: Annotated[float, Field(default=0.2, ge=0.0, le=2.0)] = 0.2
    max_output_tokens: Annotated[int, Field(default=1_024, ge=64, le=8_192)] = 1_024
    response_mode: ResponseMode = ResponseMode.CONCISE
    language: Language = Language.EN
    include_evidence: bool = True
    stream: bool = False

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        json_schema_extra={
            "examples": [
                {
                    "query": "Which noise-cancelling headphones under $300 have the best battery life?",
                    "session_id": "sess-9f2c41ab",
                    "top_k": 5,
                    "response_mode": "detailed",
                    "include_evidence": True,
                }
            ]
        },
    )

    @field_validator("query", mode="after")
    @classmethod
    def _clean_query(cls, value: str) -> str:
        cleaned = _sanitize_text(value)
        if len(cleaned) < 3:
            raise ValueError("query must contain at least 3 visible characters")
        return cleaned

    @model_validator(mode="after")
    def _validate_history(self) -> Self:
        if any(message.role is MessageRole.SYSTEM for message in self.history[1:]):
            raise ValueError("system messages are only permitted as the first history entry")
        if self.stream and self.response_mode is ResponseMode.JSON:
            raise ValueError("JSON response mode cannot be streamed")
        return self


class SearchRequest(NovaCartModel):
    """Payload for pure semantic search without generation."""

    query: Annotated[str, Field(min_length=2, max_length=1_000)]
    top_k: Annotated[int, Field(default=10, ge=1, le=100)] = 10
    score_threshold: Annotated[float, Field(default=0.0, ge=0.0, le=1.0)] = 0.0
    filters: RetrievalFilters | None = None
    offset: NonNegativeInt = 0
    include_content: bool = True

    @field_validator("query", mode="after")
    @classmethod
    def _clean_query(cls, value: str) -> str:
        cleaned = _sanitize_text(value)
        if len(cleaned) < 2:
            raise ValueError("query must contain at least 2 visible characters")
        return cleaned


class IngestDocumentRequest(NovaCartModel):
    """Payload for ingesting a single document into the vector index."""

    content: Annotated[str, Field(min_length=10, max_length=2_000_000)]
    metadata: DocumentMetadata
    chunk_size: Annotated[int, Field(default=1_000, ge=128, le=8_192)] = 1_000
    chunk_overlap: Annotated[int, Field(default=150, ge=0, le=2_048)] = 150
    overwrite: bool = False

    @model_validator(mode="after")
    def _validate_chunking(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if not self.content.strip():
            raise ValueError("content must contain visible characters")
        return self


class BulkIngestRequest(NovaCartModel):
    """Payload for ingesting a batch of documents."""

    documents: Annotated[list[IngestDocumentRequest], Field(min_length=1, max_length=500)]
    fail_fast: bool = False

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> Self:
        ids = [doc.metadata.document_id for doc in self.documents]
        if len(set(ids)) != len(ids):
            raise ValueError("document_id values must be unique within a bulk request")
        return self


class LoginRequest(NovaCartModel):
    """Credentials submitted to the authentication endpoint."""

    email: EmailStr
    password: Annotated[SecretStr, Field(min_length=12, max_length=128)]
    remember_me: bool = False
    tenant_id: Annotated[
        str | None, Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")
    ] = None

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        json_schema_extra={
            "examples": [
                {
                    "email": "analyst@novacart.io",
                    "password": "Str0ng!Passphrase",
                    "remember_me": False,
                }
            ]
        },
    )

    @field_validator("email", mode="after")
    @classmethod
    def _normalize_email(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("password", mode="after")
    @classmethod
    def _validate_password_strength(cls, value: SecretStr) -> SecretStr:
        secret = value.get_secret_value()
        missing = [label for pattern, label in _PASSWORD_RULES if not pattern.search(secret)]
        if missing:
            raise ValueError("password must contain " + ", ".join(missing))
        if secret != secret.strip():
            raise ValueError("password must not begin or end with whitespace")
        return value


class RefreshTokenRequest(NovaCartModel):
    """Payload for exchanging a refresh token for a new access token."""

    refresh_token: Annotated[
        str,
        Field(
            min_length=20,
            max_length=4_096,
            pattern=r"^[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$",
        ),
    ]


class FeedbackRequest(NovaCartModel):
    """User feedback on a previously generated answer."""

    message_id: Annotated[str, Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")]
    helpful: bool
    rating: Annotated[int | None, Field(default=None, ge=1, le=5)] = None
    comment: Annotated[str | None, Field(default=None, max_length=2_000)] = None

    @field_validator("comment", mode="after")
    @classmethod
    def _clean_comment(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = _sanitize_text(value)
        return cleaned or None


class PaginationParams(NovaCartModel):
    """Reusable offset/limit pagination parameters."""

    page: PositiveInt = 1
    page_size: Annotated[int, Field(default=20, ge=1, le=200)] = 20

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.page_size


__all__ = [
    "BulkIngestRequest",
    "ChatMessage",
    "ChatRequest",
    "FeedbackRequest",
    "IngestDocumentRequest",
    "LoginRequest",
    "MessageRole",
    "PaginationParams",
    "RefreshTokenRequest",
    "ResponseMode",
    "RetrievalFilters",
    "SearchRequest",
]