"""Shared enums and base model configuration for NovaCart Intelligence documents.

Defines the ingestion-side data contracts: document metadata, chunk records
and retrieval hits persisted in / returned from ChromaDB.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    computed_field,
    field_serializer,
    field_validator,
    model_validator,
)

_WHITESPACE_RE = re.compile(r"\s+")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


class NovaCartModel(BaseModel):
    """Base model applying the project-wide Pydantic V2 configuration."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        validate_default=True,
        populate_by_name=True,
        use_enum_values=False,
        ser_json_timedelta="float",
        frozen=False,
    )


class DocumentType(StrEnum):
    """Category of source material ingested into the knowledge base."""

    PRODUCT = "product"
    REVIEW = "review"
    FAQ = "faq"
    POLICY = "policy"
    MANUAL = "manual"
    ORDER = "order"
    SUPPORT_TICKET = "support_ticket"
    CATALOG = "catalog"
    OTHER = "other"


class SourceSystem(StrEnum):
    """System of record a document originated from."""

    CATALOG_DB = "catalog_db"
    CMS = "cms"
    ZENDESK = "zendesk"
    SHOPIFY = "shopify"
    S3 = "s3"
    MANUAL_UPLOAD = "manual_upload"
    WEB_CRAWL = "web_crawl"


class IngestionStatus(StrEnum):
    """Lifecycle state of a document in the ingestion pipeline."""

    PENDING = "pending"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXED = "indexed"
    FAILED = "failed"
    ARCHIVED = "archived"


class Language(StrEnum):
    """Supported content languages (ISO 639-1)."""

    EN = "en"
    ES = "es"
    FR = "fr"
    DE = "de"
    HI = "hi"
    JA = "ja"
    ZH = "zh"


DocumentId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9._:-]+$",
        description="Stable identifier of the source document.",
        examples=["prod-8842", "policy:returns-v3"],
    ),
]

ChunkId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=160,
        pattern=r"^[A-Za-z0-9._:-]+$",
        description="Deterministic identifier of a single chunk.",
        examples=["prod-8842::0003"],
    ),
]


class DocumentMetadata(NovaCartModel):
    """Metadata attached to every chunk stored in the vector index.

    Kept flat and JSON-scalar-only so it can be persisted directly as a
    ChromaDB metadata record.
    """

    document_id: DocumentId
    title: Annotated[str, Field(min_length=1, max_length=512)]
    document_type: DocumentType = DocumentType.OTHER
    source_system: SourceSystem = SourceSystem.MANUAL_UPLOAD
    source_uri: Annotated[str | None, Field(default=None, max_length=2_048)] = None
    language: Language = Language.EN

    sku: Annotated[str | None, Field(default=None, max_length=64)] = None
    category: Annotated[str | None, Field(default=None, max_length=128)] = None
    brand: Annotated[str | None, Field(default=None, max_length=128)] = None
    price: Annotated[float | None, Field(default=None, ge=0, le=1_000_000)] = None
    currency: Annotated[
        str | None, Field(default=None, min_length=3, max_length=3, pattern=r"^[A-Z]{3}$")
    ] = None
    rating: Annotated[float | None, Field(default=None, ge=0, le=5)] = None
    in_stock: bool | None = None

    tenant_id: Annotated[str | None, Field(default=None, max_length=64)] = None
    tags: list[str] = Field(default_factory=list, max_length=32)
    checksum: Annotated[
        str | None, Field(default=None, min_length=64, max_length=64, pattern=r"^[a-f0-9]{64}$")
    ] = None
    version: PositiveInt = 1
    ingestion_status: IngestionStatus = IngestionStatus.PENDING
    created_at: datetime = Field(default_factory=lambda: datetime.now(tz=timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(tz=timezone.utc))

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        populate_by_name=True,
        json_schema_extra={
            "examples": [
                {
                    "document_id": "prod-8842",
                    "title": "NovaCart Aurora Wireless Headphones",
                    "document_type": "product",
                    "source_system": "catalog_db",
                    "sku": "NC-AUR-BLK-01",
                    "category": "audio",
                    "brand": "Aurora",
                    "price": 249.99,
                    "currency": "USD",
                    "rating": 4.6,
                    "in_stock": True,
                    "tags": ["bluetooth", "anc"],
                }
            ]
        },
    )

    @field_validator("tags", mode="after")
    @classmethod
    def _normalize_tags(cls, value: list[str]) -> list[str]:
        seen: dict[str, None] = {}
        for tag in value:
            cleaned = _WHITESPACE_RE.sub("-", tag.strip().lower())
            if cleaned and len(cleaned) <= 64:
                seen.setdefault(cleaned, None)
        return list(seen)

    @field_validator("created_at", "updated_at", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)

    @model_validator(mode="after")
    def _validate_consistency(self) -> Self:
        if self.price is not None and self.currency is None:
            raise ValueError("currency is required when price is provided")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at must not precede created_at")
        if self.document_type is DocumentType.PRODUCT and not self.sku:
            raise ValueError("sku is required for product documents")
        return self

    @field_serializer("created_at", "updated_at")
    def _serialize_datetimes(self, value: datetime) -> str:
        return value.astimezone(timezone.utc).isoformat(timespec="milliseconds")

    def to_chroma_metadata(self) -> dict[str, str | int | float | bool]:
        """Flatten to ChromaDB-compatible scalar metadata (``None`` values dropped)."""
        raw = self.model_dump(mode="json", exclude_none=True)
        flat: dict[str, str | int | float | bool] = {}
        for key, value in raw.items():
            if isinstance(value, list):
                if value:
                    flat[key] = ",".join(str(item) for item in value)
            elif isinstance(value, (str, int, float, bool)):
                flat[key] = value
        return flat

    @classmethod
    def from_chroma_metadata(cls, payload: dict[str, Any]) -> DocumentMetadata:
        """Rebuild a model instance from flattened ChromaDB metadata."""
        data = dict(payload)
        tags = data.get("tags")
        if isinstance(tags, str):
            data["tags"] = [tag for tag in tags.split(",") if tag]
        known = set(cls.model_fields)
        return cls.model_validate({k: v for k, v in data.items() if k in known})


class DocumentChunk(NovaCartModel):
    """A single embedded slice of a source document."""

    chunk_id: ChunkId
    document_id: DocumentId
    chunk_index: NonNegativeInt
    content: Annotated[str, Field(min_length=1, max_length=32_000)]
    metadata: DocumentMetadata
    token_count: Annotated[int | None, Field(default=None, ge=0, le=100_000)] = None
    start_char: NonNegativeInt = 0
    end_char: NonNegativeInt | None = None
    embedding: Annotated[list[float] | None, Field(default=None, max_length=4_096)] = None
    embedding_model: Annotated[str | None, Field(default=None, max_length=256)] = None

    @field_validator("content", mode="after")
    @classmethod
    def _reject_blank_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must contain non-whitespace characters")
        return value

    @model_validator(mode="after")
    def _validate_offsets(self) -> Self:
        if self.chunk_id.split("::", 1)[0] != self.document_id:
            raise ValueError("chunk_id must be prefixed with '<document_id>::'")
        if self.end_char is not None and self.end_char < self.start_char:
            raise ValueError("end_char must be greater than or equal to start_char")
        if self.embedding is not None and not self.embedding:
            raise ValueError("embedding must not be an empty vector")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def content_hash(self) -> str:
        """SHA-256 of the chunk content, used for idempotent upserts."""
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()

    @classmethod
    def build_chunk_id(cls, document_id: str, chunk_index: int) -> str:
        """Produce the canonical deterministic chunk identifier."""
        if not _SAFE_ID_RE.match(document_id):
            raise ValueError("document_id contains unsupported characters")
        return f"{document_id}::{chunk_index:04d}"


class Document(NovaCartModel):
    """A complete source document prior to (or alongside) chunking."""

    document_id: DocumentId = Field(default_factory=lambda: uuid.uuid4().hex)
    content: Annotated[str, Field(min_length=1, max_length=2_000_000)]
    metadata: DocumentMetadata
    chunks: Annotated[list[DocumentChunk], Field(default_factory=list, max_length=10_000)] 

    @model_validator(mode="after")
    def _validate_identity(self) -> Self:
        if self.metadata.document_id != self.document_id:
            raise ValueError("metadata.document_id must match document_id")
        if not self.content.strip():
            raise ValueError("content must contain non-whitespace characters")
        indices = [chunk.chunk_index for chunk in self.chunks]
        if len(set(indices)) != len(indices):
            raise ValueError("chunk_index values must be unique within a document")
        if any(chunk.document_id != self.document_id for chunk in self.chunks):
            raise ValueError("all chunks must belong to the parent document")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()


class RetrievedChunk(NovaCartModel):
    """A chunk returned by the retriever together with its similarity score."""

    chunk_id: ChunkId
    document_id: DocumentId
    content: Annotated[str, Field(min_length=1, max_length=32_000)]
    metadata: DocumentMetadata
    score: Annotated[float, Field(ge=0.0, le=1.0)]
    distance: Annotated[float | None, Field(default=None, ge=0.0)] = None
    rank: PositiveInt = 1

    @model_validator(mode="after")
    def _round_score(self) -> Self:
        object.__setattr__(self, "score", round(self.score, 6))
        return self


__all__ = [
    "ChunkId",
    "Document",
    "DocumentChunk",
    "DocumentId",
    "DocumentMetadata",
    "DocumentType",
    "IngestionStatus",
    "Language",
    "NovaCartModel",
    "RetrievedChunk",
    "SourceSystem",
]