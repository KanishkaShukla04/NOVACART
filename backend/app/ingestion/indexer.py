"""ChromaDB indexing for NovaCart Intelligence.

Persists embedded chunks with their full metadata, and orchestrates the
end-to-end pipeline: load → parse → chunk → embed → index.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.ingestion.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    Chunk,
    ChunkingError,
    chunk_parsed_document,
    deduplicate_chunks,
)
from app.ingestion.embeddings import (
    EmbeddedChunk,
    EmbeddingError,
    SentenceTransformerEmbeddings,
    embed_chunks,
    get_embedder,
)
from app.ingestion.loader import (
    DocumentLoadError,
    RawDocument,
    UnsupportedFormatError,
    load_directory,
    load_file,
)
from app.ingestion.parser import ParsedDocument, ParserError, parse_document

if TYPE_CHECKING:  # pragma: no cover
    from chromadb.api import ClientAPI
    from chromadb.api.models.Collection import Collection

logger = get_logger(__name__)

UPSERT_BATCH_SIZE: Final[int] = 256
_SCALAR_TYPES: Final[tuple[type, ...]] = (str, int, float, bool)


class IndexingError(RuntimeError):
    """Raised when the vector store cannot be reached or written to."""


@dataclass(slots=True)
class IndexStats:
    """Summary of a single ingestion run."""

    documents_processed: int = 0
    documents_failed: int = 0
    chunks_created: int = 0
    chunks_indexed: int = 0
    duplicates_removed: int = 0
    duration_ms: float = 0.0
    errors: list[str] = field(default_factory=list)

    def merge(self, other: IndexStats) -> IndexStats:
        return IndexStats(
            documents_processed=self.documents_processed + other.documents_processed,
            documents_failed=self.documents_failed + other.documents_failed,
            chunks_created=self.chunks_created + other.chunks_created,
            chunks_indexed=self.chunks_indexed + other.chunks_indexed,
            duplicates_removed=self.duplicates_removed + other.duplicates_removed,
            duration_ms=self.duration_ms + other.duration_ms,
            errors=[*self.errors, *other.errors],
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "documents_processed": self.documents_processed,
            "documents_failed": self.documents_failed,
            "chunks_created": self.chunks_created,
            "chunks_indexed": self.chunks_indexed,
            "duplicates_removed": self.duplicates_removed,
            "duration_ms": round(self.duration_ms, 2),
            "errors": self.errors[:50],
        }


def sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Flatten metadata to the JSON scalars ChromaDB accepts.

    Lists are joined with commas, ``None`` values are dropped and oversized
    strings are truncated so that nothing silently fails at write time.
    """
    flat: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        safe_key = str(key).strip()
        if not safe_key or value is None:
            continue
        if isinstance(value, bool) or isinstance(value, (int, float)):
            flat[safe_key] = value
        elif isinstance(value, str):
            trimmed = value.strip()
            if trimmed:
                flat[safe_key] = trimmed[:4_000]
        elif isinstance(value, (list, tuple, set)):
            joined = ",".join(str(item) for item in value if item is not None)
            if joined:
                flat[safe_key] = joined[:4_000]
        elif isinstance(value, dict):
            for nested_key, nested_value in value.items():
                if isinstance(nested_value, _SCALAR_TYPES):
                    flat[f"{safe_key}_{nested_key}"[:64]] = nested_value
        else:
            flat[safe_key] = str(value)[:4_000]
    return flat


@lru_cache(maxsize=1)
def get_chroma_client() -> "ClientAPI":
    """Return the process-wide persistent ChromaDB client."""
    try:
        import chromadb
        from chromadb.config import Settings as ChromaSettings
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise IndexingError("chromadb is required for vector indexing") from exc

    cfg = get_settings()
    cfg.CHROMA_PERSIST_DIRECTORY.mkdir(parents=True, exist_ok=True)

    try:
        client = chromadb.PersistentClient(
            path=str(cfg.CHROMA_PERSIST_DIRECTORY),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False),
        )
        client.heartbeat()
    except Exception as exc:
        raise IndexingError(f"Failed to initialise ChromaDB client: {exc}") from exc

    logger.info(
        "connected to ChromaDB",
        extra={"path": str(cfg.CHROMA_PERSIST_DIRECTORY)},
    )
    return client


def get_collection(
    name: str | None = None,
    *,
    settings: Settings | None = None,
    client: "ClientAPI | None" = None,
) -> "Collection":
    """Get or create the configured ChromaDB collection."""
    cfg = settings or get_settings()
    active_client = client or get_chroma_client()
    collection_name = name or cfg.CHROMA_COLLECTION_NAME

    try:
        return active_client.get_or_create_collection(
            name=collection_name,
            metadata={
                "hnsw:space": cfg.CHROMA_DISTANCE_FUNCTION,
                "embedding_model": cfg.EMBEDDING_MODEL_NAME,
                "application": cfg.APP_NAME,
            },
        )
    except Exception as exc:
        raise IndexingError(f"Failed to open collection '{collection_name}': {exc}") from exc


def index_embedded_chunks(
    embedded: Sequence[EmbeddedChunk],
    *,
    collection: "Collection | None" = None,
    batch_size: int = UPSERT_BATCH_SIZE,
) -> int:
    """Upsert embedded chunks into ChromaDB, preserving all metadata."""
    if not embedded:
        return 0

    target = collection or get_collection()
    written = 0

    for offset in range(0, len(embedded), batch_size):
        window = embedded[offset : offset + batch_size]
        ids = [item.chunk.chunk_id for item in window]
        documents = [item.chunk.content for item in window]
        embeddings = [item.embedding for item in window]
        metadatas = [
            sanitize_metadata(
                {
                    **item.chunk.metadata,
                    "document_id": item.chunk.document_id,
                    "chunk_id": item.chunk.chunk_id,
                    "chunk_index": item.chunk.chunk_index,
                    "content_hash": item.chunk.content_hash,
                }
            )
            for item in window
        ]

        try:
            target.upsert(
                ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas
            )
        except Exception as exc:
            raise IndexingError(f"Failed to upsert batch at offset {offset}: {exc}") from exc

        written += len(window)

    logger.info(
        "indexed chunks",
        extra={"chunks": written, "collection": target.name},
    )
    return written


def index_chunks(
    chunks: Sequence[Chunk],
    *,
    collection: "Collection | None" = None,
    embedder: SentenceTransformerEmbeddings | None = None,
) -> int:
    """Embed and index a sequence of chunks."""
    if not chunks:
        return 0
    embedded = embed_chunks(chunks, embedder=embedder or get_embedder())
    return index_embedded_chunks(embedded, collection=collection)


def delete_document(
    document_id: str, *, collection: "Collection | None" = None
) -> int:
    """Delete every chunk belonging to ``document_id``. Returns the count removed."""
    target = collection or get_collection()
    try:
        existing = target.get(where={"document_id": document_id}, include=[])
        ids = existing.get("ids") or []
        if ids:
            target.delete(ids=ids)
    except Exception as exc:
        raise IndexingError(f"Failed to delete document '{document_id}': {exc}") from exc

    logger.info("deleted document", extra={"document_id": document_id, "chunks": len(ids)})
    return len(ids)


def document_exists(document_id: str, *, collection: "Collection | None" = None) -> bool:
    """Report whether any chunk for ``document_id`` is already indexed."""
    target = collection or get_collection()
    try:
        result = target.get(where={"document_id": document_id}, limit=1, include=[])
        return bool(result.get("ids"))
    except Exception as exc:
        raise IndexingError(f"Failed to query document '{document_id}': {exc}") from exc


def collection_stats(collection: "Collection | None" = None) -> dict[str, Any]:
    """Return basic collection statistics for health and admin endpoints."""
    target = collection or get_collection()
    try:
        return {
            "collection": target.name,
            "chunk_count": target.count(),
            "metadata": dict(target.metadata or {}),
        }
    except Exception as exc:
        raise IndexingError(f"Failed to read collection stats: {exc}") from exc


def reset_collection(
    name: str | None = None, *, settings: Settings | None = None
) -> None:
    """Drop and recreate the collection. Destructive; intended for reindexing."""
    cfg = settings or get_settings()
    client = get_chroma_client()
    collection_name = name or cfg.CHROMA_COLLECTION_NAME
    try:
        client.delete_collection(name=collection_name)
    except Exception as exc:
        logger.warning(
            "collection delete skipped",
            extra={"collection": collection_name, "error": str(exc)},
        )
    get_collection(collection_name, settings=cfg, client=client)
    logger.warning("collection reset", extra={"collection": collection_name})


# ---------------------------------------------------------------------- #
# End-to-end pipeline
# ---------------------------------------------------------------------- #
def _pipeline_for_raw(
    raw: RawDocument,
    *,
    chunk_size: int,
    chunk_overlap: int,
    overwrite: bool,
    collection: "Collection",
    embedder: SentenceTransformerEmbeddings,
) -> IndexStats:
    stats = IndexStats()
    parsed_documents: list[ParsedDocument] = parse_document(raw)

    all_chunks: list[Chunk] = []
    for parsed in parsed_documents:
        if overwrite:
            delete_document(parsed.document_id, collection=collection)
        elif document_exists(parsed.document_id, collection=collection):
            logger.info(
                "skipping already indexed document",
                extra={"document_id": parsed.document_id},
            )
            continue
        try:
            all_chunks.extend(
                chunk_parsed_document(
                    parsed, chunk_size=chunk_size, chunk_overlap=chunk_overlap
                )
            )
        except ChunkingError as exc:
            stats.errors.append(f"{parsed.document_id}: {exc}")

    stats.chunks_created = len(all_chunks)
    deduped = deduplicate_chunks(all_chunks)
    stats.duplicates_removed = len(all_chunks) - len(deduped)
    stats.chunks_indexed = index_chunks(deduped, collection=collection, embedder=embedder)
    stats.documents_processed = 1
    return stats


def ingest_file(
    path: str | os.PathLike[str],
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    overwrite: bool = False,
    extra_metadata: dict[str, Any] | None = None,
    settings: Settings | None = None,
) -> IndexStats:
    """Run the full pipeline for a single file."""
    cfg = settings or get_settings()
    started = time.perf_counter()
    collection = get_collection(settings=cfg)
    embedder = get_embedder()

    try:
        raw = load_file(path, extra_metadata=extra_metadata)
        stats = _pipeline_for_raw(
            raw,
            chunk_size=chunk_size or cfg.CHUNK_SIZE or DEFAULT_CHUNK_SIZE,
            chunk_overlap=chunk_overlap or cfg.CHUNK_OVERLAP or DEFAULT_CHUNK_OVERLAP,
            overwrite=overwrite,
            collection=collection,
            embedder=embedder,
        )
    except (DocumentLoadError, UnsupportedFormatError, ParserError, EmbeddingError) as exc:
        logger.error("ingestion failed", extra={"path": str(path), "error": str(exc)})
        stats = IndexStats(documents_failed=1, errors=[f"{path}: {exc}"])

    stats.duration_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info("ingestion complete", extra=stats.as_dict())
    return stats


def ingest_directory(
    directory: str | os.PathLike[str],
    *,
    recursive: bool = True,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    overwrite: bool = False,
    extra_metadata: dict[str, Any] | None = None,
    settings: Settings | None = None,
) -> IndexStats:
    """Run the full pipeline for every supported file beneath ``directory``."""
    cfg = settings or get_settings()
    started = time.perf_counter()
    collection = get_collection(settings=cfg)
    embedder = get_embedder()
    total = IndexStats()

    size = chunk_size or cfg.CHUNK_SIZE or DEFAULT_CHUNK_SIZE
    overlap = chunk_overlap or cfg.CHUNK_OVERLAP or DEFAULT_CHUNK_OVERLAP

    for raw in load_directory(
        directory, recursive=recursive, extra_metadata=extra_metadata, skip_errors=True
    ):
        try:
            total = total.merge(
                _pipeline_for_raw(
                    raw,
                    chunk_size=size,
                    chunk_overlap=overlap,
                    overwrite=overwrite,
                    collection=collection,
                    embedder=embedder,
                )
            )
        except (ParserError, EmbeddingError, IndexingError) as exc:
            logger.warning(
                "document failed during ingestion",
                extra={"file": raw.source_path.name, "error": str(exc)},
            )
            total = total.merge(
                IndexStats(documents_failed=1, errors=[f"{raw.source_path.name}: {exc}"])
            )

    total.duration_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info("directory ingestion complete", extra=total.as_dict())
    return total


def ingest_parsed_documents(
    documents: Iterable[ParsedDocument],
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    overwrite: bool = False,
    settings: Settings | None = None,
) -> IndexStats:
    """Index already-parsed documents, e.g. content supplied via the API."""
    cfg = settings or get_settings()
    started = time.perf_counter()
    collection = get_collection(settings=cfg)
    embedder = get_embedder()
    stats = IndexStats()

    size = chunk_size or cfg.CHUNK_SIZE or DEFAULT_CHUNK_SIZE
    overlap = chunk_overlap or cfg.CHUNK_OVERLAP or DEFAULT_CHUNK_OVERLAP
    pending: list[Chunk] = []

    for parsed in documents:
        try:
            if overwrite:
                delete_document(parsed.document_id, collection=collection)
            pending.extend(
                chunk_parsed_document(parsed, chunk_size=size, chunk_overlap=overlap)
            )
            stats.documents_processed += 1
        except (ChunkingError, IndexingError) as exc:
            stats.documents_failed += 1
            stats.errors.append(f"{parsed.document_id}: {exc}")

    stats.chunks_created = len(pending)
    deduped = deduplicate_chunks(pending)
    stats.duplicates_removed = len(pending) - len(deduped)
    stats.chunks_indexed = index_chunks(deduped, collection=collection, embedder=embedder)
    stats.duration_ms = round((time.perf_counter() - started) * 1000, 2)

    logger.info("parsed-document ingestion complete", extra=stats.as_dict())
    return stats


__all__ = [
    "UPSERT_BATCH_SIZE",
    "IndexStats",
    "IndexingError",
    "collection_stats",
    "delete_document",
    "document_exists",
    "get_chroma_client",
    "get_collection",
    "index_chunks",
    "index_embedded_chunks",
    "ingest_directory",
    "ingest_file",
    "ingest_parsed_documents",
    "reset_collection",
    "sanitize_metadata",
]