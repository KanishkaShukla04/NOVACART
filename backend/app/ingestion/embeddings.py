"""Embedding generation for NovaCart Intelligence.

Wraps ``sentence-transformers/all-MiniLM-L6-v2`` behind a process-wide cached
singleton and exposes a LangChain-compatible ``Embeddings`` implementation so
the same model backs both ingestion and query-time retrieval.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final

from langchain_core.embeddings import Embeddings

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.ingestion.chunker import Chunk

if TYPE_CHECKING:  # pragma: no cover
    from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)

DEFAULT_MODEL_NAME: Final[str] = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIMENSION: Final[int] = 384
QUERY_PREFIX: Final[str] = ""

_model_lock: Final[threading.Lock] = threading.Lock()


class EmbeddingError(RuntimeError):
    """Raised when the embedding model cannot be loaded or applied."""


@dataclass(slots=True)
class EmbeddedChunk:
    """A chunk paired with its dense vector representation."""

    chunk: Chunk
    embedding: list[float]

    @property
    def dimension(self) -> int:
        return len(self.embedding)


@lru_cache(maxsize=4)
def _load_model(model_name: str, device: str) -> "SentenceTransformer":
    """Load and cache a SentenceTransformer instance per (model, device)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise EmbeddingError("sentence-transformers is required to generate embeddings") from exc

    started = time.perf_counter()
    with _model_lock:
        try:
            model = SentenceTransformer(model_name, device=device)
        except Exception as exc:
            raise EmbeddingError(f"Failed to load embedding model '{model_name}': {exc}") from exc

    logger.info(
        "loaded embedding model",
        extra={
            "model": model_name,
            "device": device,
            "dimension": model.get_sentence_embedding_dimension(),
            "load_seconds": round(time.perf_counter() - started, 3),
        },
    )
    return model


def get_embedding_model(settings: Settings | None = None) -> "SentenceTransformer":
    """Return the shared SentenceTransformer configured from settings."""
    cfg = settings or get_settings()
    return _load_model(cfg.EMBEDDING_MODEL_NAME, cfg.EMBEDDING_DEVICE)


def get_embedding_dimension(settings: Settings | None = None) -> int:
    """Return the output dimensionality of the configured model."""
    dimension = get_embedding_model(settings).get_sentence_embedding_dimension()
    return int(dimension or DEFAULT_EMBEDDING_DIMENSION)


def warm_up(settings: Settings | None = None) -> int:
    """Eagerly load the model at startup so the first request is not penalised."""
    model = get_embedding_model(settings)
    model.encode(["warm up"], show_progress_bar=False)
    return int(model.get_sentence_embedding_dimension() or DEFAULT_EMBEDDING_DIMENSION)


class SentenceTransformerEmbeddings(Embeddings):
    """LangChain ``Embeddings`` backed by a local SentenceTransformer model."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        device: str | None = None,
        batch_size: int | None = None,
        normalize: bool | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.model_name = model_name or cfg.EMBEDDING_MODEL_NAME
        self.device = device or cfg.EMBEDDING_DEVICE
        self.batch_size = batch_size or cfg.EMBEDDING_BATCH_SIZE
        self.normalize = cfg.EMBEDDING_NORMALIZE if normalize is None else normalize
        self._model = _load_model(self.model_name, self.device)

    @property
    def dimension(self) -> int:
        return int(
            self._model.get_sentence_embedding_dimension() or DEFAULT_EMBEDDING_DIMENSION
        )

    def _encode(self, texts: Sequence[str], *, show_progress: bool = False) -> list[list[float]]:
        if not texts:
            return []
        cleaned = [text if text and text.strip() else " " for text in texts]
        started = time.perf_counter()
        try:
            vectors = self._model.encode(
                cleaned,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
                show_progress_bar=show_progress,
            )
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

        logger.debug(
            "encoded texts",
            extra={
                "count": len(cleaned),
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                "model": self.model_name,
            },
        )
        return [vector.tolist() for vector in vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents for indexing."""
        return self._encode(texts, show_progress=len(texts) > 256)

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""
        if not text or not text.strip():
            raise EmbeddingError("Cannot embed an empty query")
        return self._encode([f"{QUERY_PREFIX}{text}"])[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        import asyncio

        return await asyncio.to_thread(self.embed_documents, texts)

    async def aembed_query(self, text: str) -> list[float]:
        import asyncio

        return await asyncio.to_thread(self.embed_query, text)


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformerEmbeddings:
    """Return the process-wide embeddings adapter."""
    return SentenceTransformerEmbeddings()


def embed_texts(
    texts: Sequence[str], *, embedder: SentenceTransformerEmbeddings | None = None
) -> list[list[float]]:
    """Embed raw strings using the shared embedder."""
    return (embedder or get_embedder()).embed_documents(list(texts))


def embed_query(text: str, *, embedder: SentenceTransformerEmbeddings | None = None) -> list[float]:
    """Embed a search query using the shared embedder."""
    return (embedder or get_embedder()).embed_query(text)


def embed_chunks(
    chunks: Sequence[Chunk],
    *,
    embedder: SentenceTransformerEmbeddings | None = None,
    batch_size: int | None = None,
) -> list[EmbeddedChunk]:
    """Embed chunks in batches, returning chunk/vector pairs."""
    if not chunks:
        return []

    active = embedder or get_embedder()
    size = batch_size or active.batch_size
    started = time.perf_counter()
    embedded: list[EmbeddedChunk] = []

    for offset in range(0, len(chunks), size):
        window = chunks[offset : offset + size]
        vectors = active.embed_documents([chunk.content for chunk in window])
        if len(vectors) != len(window):
            raise EmbeddingError(
                f"Embedding count mismatch: expected {len(window)}, received {len(vectors)}"
            )
        embedded.extend(
            EmbeddedChunk(chunk=chunk, embedding=vector) for chunk, vector in zip(window, vectors)
        )

    logger.info(
        "embedded chunks",
        extra={
            "chunks": len(embedded),
            "dimension": embedded[0].dimension if embedded else 0,
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            "model": active.model_name,
        },
    )
    return embedded


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity between two vectors, clamped to ``[-1, 1]``."""
    if len(left) != len(right):
        raise EmbeddingError("Vectors must share the same dimensionality")

    dot = sum(a * b for a, b in zip(left, right))
    norm_left = sum(a * a for a in left) ** 0.5
    norm_right = sum(b * b for b in right) ** 0.5
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_left * norm_right)))


def describe_model(settings: Settings | None = None) -> dict[str, Any]:
    """Return non-sensitive model details for health and info endpoints."""
    cfg = settings or get_settings()
    return {
        "model": cfg.EMBEDDING_MODEL_NAME,
        "device": cfg.EMBEDDING_DEVICE,
        "batch_size": cfg.EMBEDDING_BATCH_SIZE,
        "normalize": cfg.EMBEDDING_NORMALIZE,
        "dimension": get_embedding_dimension(cfg),
    }


__all__ = [
    "DEFAULT_EMBEDDING_DIMENSION",
    "DEFAULT_MODEL_NAME",
    "EmbeddedChunk",
    "EmbeddingError",
    "SentenceTransformerEmbeddings",
    "cosine_similarity",
    "describe_model",
    "embed_chunks",
    "embed_query",
    "embed_texts",
    "get_embedder",
    "get_embedding_dimension",
    "get_embedding_model",
    "warm_up",
]