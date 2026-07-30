"""ChromaDB vector store access layer for NovaCart Intelligence.

Wraps the persistent Chroma collection behind a narrow interface used by the
retrieval layer: similarity search by embedding or text, metadata-only lookups
and collection introspection. Every hit carries its full source metadata.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.ingestion.embeddings import SentenceTransformerEmbeddings, get_embedder
from app.ingestion.indexer import (
    IndexingError,
    get_chroma_client,
    get_collection,
    sanitize_metadata,
)

if TYPE_CHECKING:  # pragma: no cover
    from chromadb.api.models.Collection import Collection

logger = get_logger(__name__)

MAX_FETCH_MULTIPLIER: Final[int] = 4
MAX_CANDIDATES: Final[int] = 200


class VectorStoreError(RuntimeError):
    """Raised when the vector store cannot serve a query."""


@dataclass(slots=True)
class SearchHit:
    """A single retrieval result together with its complete source metadata."""

    chunk_id: str
    document_id: str
    content: str
    score: float
    distance: float
    rank: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def title(self) -> str:
        return str(self.metadata.get("title") or self.document_id)

    @property
    def source_uri(self) -> str | None:
        value = self.metadata.get("source_uri") or self.metadata.get("file_name")
        return str(value) if value else None

    def source(self) -> dict[str, Any]:
        """Provenance block returned alongside every answer."""
        keys = (
            "title", "source_uri", "file_name", "file_format", "page",
            "department", "warehouse", "supplier", "sku", "brand", "category",
            "document_type", "created_at", "updated_at", "modified_at",
            "checksum", "chunk_index", "row_index", "record_index",
        )
        block = {key: self.metadata[key] for key in keys if self.metadata.get(key) is not None}
        block.update(
            {
                "chunk_id": self.chunk_id,
                "document_id": self.document_id,
                "score": self.score,
                "rank": self.rank,
            }
        )
        return block

    def snippet(self, length: int = 400) -> str:
        text = self.content.strip()
        return text if len(text) <= length else text[: length - 1].rstrip() + "…"

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "content": self.content,
            "score": self.score,
            "distance": self.distance,
            "rank": self.rank,
            "metadata": self.metadata,
            "source": self.source(),
        }


def distance_to_score(distance: float, space: str = "cosine") -> float:
    """Convert a Chroma distance into a ``[0, 1]`` similarity score."""
    if distance is None or (isinstance(distance, float) and math.isnan(distance)):
        return 0.0
    if space == "cosine":
        return max(0.0, min(1.0, 1.0 - float(distance) / 2.0)) if distance > 1.0 else max(
            0.0, min(1.0, 1.0 - float(distance))
        )
    if space == "ip":
        return max(0.0, min(1.0, 1.0 / (1.0 + math.exp(-float(distance)))))
    return max(0.0, min(1.0, 1.0 / (1.0 + float(distance))))


class VectorStore:
    """Thin, dependency-injectable facade over a ChromaDB collection."""

    def __init__(
        self,
        *,
        collection: "Collection | None" = None,
        embedder: SentenceTransformerEmbeddings | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._collection = collection
        self._embedder = embedder

    # -- lazy resources ------------------------------------------------ #
    @property
    def collection(self) -> "Collection":
        if self._collection is None:
            self._collection = get_collection(settings=self.settings)
        return self._collection

    @property
    def embedder(self) -> SentenceTransformerEmbeddings:
        if self._embedder is None:
            self._embedder = get_embedder()
        return self._embedder

    @property
    def distance_space(self) -> str:
        metadata = dict(self.collection.metadata or {})
        return str(metadata.get("hnsw:space", self.settings.CHROMA_DISTANCE_FUNCTION))

    # -- queries ------------------------------------------------------- #
    def similarity_search_by_vector(
        self,
        embedding: Sequence[float],
        *,
        top_k: int | None = None,
        where: dict[str, Any] | None = None,
        where_document: dict[str, Any] | None = None,
        score_threshold: float | None = None,
        fetch_multiplier: int = 1,
    ) -> list[SearchHit]:
        """Nearest-neighbour search for a pre-computed query embedding."""
        k = top_k or self.settings.RETRIEVER_TOP_K
        if k <= 0:
            raise VectorStoreError("top_k must be a positive integer")

        n_results = min(MAX_CANDIDATES, max(k, k * max(1, fetch_multiplier)))
        threshold = (
            self.settings.RETRIEVER_SCORE_THRESHOLD
            if score_threshold is None
            else score_threshold
        )

        started = time.perf_counter()
        try:
            raw = self.collection.query(
                query_embeddings=[list(embedding)],
                n_results=n_results,
                where=where or None,
                where_document=where_document or None,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Vector search failed: {exc}") from exc

        hits = self._to_hits(raw, threshold=threshold)
        logger.debug(
            "vector search complete",
            extra={
                "requested_k": k,
                "candidates": n_results,
                "returned": len(hits),
                "filtered": where is not None,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            },
        )
        return hits[:k]

    def similarity_search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        where: dict[str, Any] | None = None,
        where_document: dict[str, Any] | None = None,
        score_threshold: float | None = None,
        fetch_multiplier: int = 1,
    ) -> list[SearchHit]:
        """Embed ``query`` and run a nearest-neighbour search."""
        if not query or not query.strip():
            raise VectorStoreError("query must not be empty")
        embedding = self.embedder.embed_query(query)
        return self.similarity_search_by_vector(
            embedding,
            top_k=top_k,
            where=where,
            where_document=where_document,
            score_threshold=score_threshold,
            fetch_multiplier=fetch_multiplier,
        )

    def get_by_metadata(
        self,
        where: dict[str, Any],
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[SearchHit]:
        """Metadata-only lookup with no vector comparison."""
        try:
            raw = self.collection.get(
                where=where or None,
                limit=max(1, min(limit, 1_000)),
                offset=max(0, offset),
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Metadata lookup failed: {exc}") from exc

        ids = raw.get("ids") or []
        documents = raw.get("documents") or []
        metadatas = raw.get("metadatas") or []

        return [
            SearchHit(
                chunk_id=str(chunk_id),
                document_id=str((metadatas[i] or {}).get("document_id", chunk_id)),
                content=str(documents[i] if i < len(documents) else ""),
                score=1.0,
                distance=0.0,
                rank=i + 1,
                metadata=dict(metadatas[i] or {}),
            )
            for i, chunk_id in enumerate(ids)
        ]

    def get_document_chunks(self, document_id: str, *, limit: int = 500) -> list[SearchHit]:
        """Return every indexed chunk for a document, ordered by chunk index."""
        hits = self.get_by_metadata({"document_id": document_id}, limit=limit)
        return sorted(hits, key=lambda hit: int(hit.metadata.get("chunk_index", 0)))

    def count(self, where: dict[str, Any] | None = None) -> int:
        """Count indexed chunks, optionally restricted by a metadata filter."""
        try:
            if not where:
                return int(self.collection.count())
            result = self.collection.get(where=where, include=[])
            return len(result.get("ids") or [])
        except Exception as exc:
            raise VectorStoreError(f"Count failed: {exc}") from exc

    def distinct_values(self, key: str, *, limit: int = 10_000) -> list[str]:
        """Return the distinct values present for a metadata key (facet support)."""
        try:
            result = self.collection.get(limit=limit, include=["metadatas"])
        except Exception as exc:
            raise VectorStoreError(f"Facet lookup failed for '{key}': {exc}") from exc

        values = {
            str(metadata.get(key))
            for metadata in (result.get("metadatas") or [])
            if metadata and metadata.get(key) is not None
        }
        return sorted(values)

    def stats(self) -> dict[str, Any]:
        """Collection statistics for health and admin endpoints."""
        return {
            "collection": self.collection.name,
            "chunk_count": self.count(),
            "distance_space": self.distance_space,
            "embedding_model": self.settings.EMBEDDING_MODEL_NAME,
            "persist_directory": str(self.settings.CHROMA_PERSIST_DIRECTORY),
        }

    def heartbeat(self) -> bool:
        """Report whether the underlying Chroma client is reachable."""
        try:
            get_chroma_client().heartbeat()
            return True
        except (IndexingError, Exception):  # noqa: B014 - health probe must not raise
            return False

    def upsert_raw(
        self,
        *,
        ids: Sequence[str],
        documents: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        metadatas: Sequence[dict[str, Any]],
    ) -> int:
        """Low-level upsert used by admin tooling and tests."""
        if not ids:
            return 0
        try:
            self.collection.upsert(
                ids=list(ids),
                documents=list(documents),
                embeddings=[list(vector) for vector in embeddings],
                metadatas=[sanitize_metadata(metadata) for metadata in metadatas],
            )
        except Exception as exc:
            raise VectorStoreError(f"Upsert failed: {exc}") from exc
        return len(ids)

    # -- internals ----------------------------------------------------- #
    def _to_hits(self, raw: dict[str, Any], *, threshold: float) -> list[SearchHit]:
        ids = (raw.get("ids") or [[]])[0]
        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]
        space = self.distance_space

        hits: list[SearchHit] = []
        for position, chunk_id in enumerate(ids):
            metadata = dict(metadatas[position] or {}) if position < len(metadatas) else {}
            distance = float(distances[position]) if position < len(distances) else 0.0
            score = distance_to_score(distance, space)
            if score < threshold:
                continue
            hits.append(
                SearchHit(
                    chunk_id=str(chunk_id),
                    document_id=str(metadata.get("document_id", chunk_id)),
                    content=str(documents[position] if position < len(documents) else ""),
                    score=round(score, 6),
                    distance=round(distance, 6),
                    rank=len(hits) + 1,
                    metadata=metadata,
                )
            )
        return hits


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Return the process-wide vector store facade."""
    return VectorStore()


__all__ = [
    "MAX_CANDIDATES",
    "MAX_FETCH_MULTIPLIER",
    "SearchHit",
    "VectorStore",
    "VectorStoreError",
    "distance_to_score",
    "get_vector_store",
]