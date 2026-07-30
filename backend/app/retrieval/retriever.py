"""Retrieval orchestration for NovaCart Intelligence.

Composes the vector store, metadata filtering and reranking into a single
entry point. Every returned result carries its complete source metadata.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document as LCDocument
from langchain_core.retrievers import BaseRetriever
from pydantic import Field as PydanticField

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.retrieval.metadata_filter import MetadataFilter, apply_filter
from app.retrieval.reranker import RerankStrategy, RerankWeights, rerank
from app.retrieval.vectorstore import (
    MAX_CANDIDATES,
    SearchHit,
    VectorStore,
    VectorStoreError,
    get_vector_store,
)

logger = get_logger(__name__)

DEFAULT_FETCH_MULTIPLIER = 4


class RetrievalError(RuntimeError):
    """Raised when a retrieval request cannot be served."""


@dataclass(slots=True)
class RetrievalResult:
    """Outcome of a retrieval call, including diagnostics for observability."""

    query: str
    hits: list[SearchHit] = field(default_factory=list)
    candidates_examined: int = 0
    filtered_out: int = 0
    top_k: int = 0
    strategy: str = str(RerankStrategy.HEURISTIC)
    filters: dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0

    @property
    def is_empty(self) -> bool:
        return not self.hits

    @property
    def top_score(self) -> float | None:
        return max((hit.score for hit in self.hits), default=None)

    def sources(self) -> list[dict[str, Any]]:
        """Provenance blocks for every hit, in rank order."""
        return [hit.source() for hit in self.hits]

    def context(self, *, separator: str = "\n\n---\n\n", max_chars: int | None = None) -> str:
        """Concatenate hit contents into a prompt-ready context block."""
        blocks: list[str] = []
        used = 0
        for hit in self.hits:
            block = f"[{hit.rank}] {hit.title}\n{hit.content}"
            if max_chars is not None and used + len(block) > max_chars:
                break
            blocks.append(block)
            used += len(block) + len(separator)
        return separator.join(blocks)

    def to_langchain(self) -> list[LCDocument]:
        return [
            LCDocument(page_content=hit.content, metadata={**hit.metadata, **hit.source()})
            for hit in self.hits
        ]

    def as_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "top_k": self.top_k,
            "strategy": self.strategy,
            "candidates_examined": self.candidates_examined,
            "filtered_out": self.filtered_out,
            "returned": len(self.hits),
            "top_score": self.top_score,
            "filters": self.filters,
            "duration_ms": round(self.duration_ms, 2),
            "results": [hit.as_dict() for hit in self.hits],
        }


class Retriever:
    """Semantic retriever with metadata filtering and pluggable reranking."""

    def __init__(
        self,
        *,
        vector_store: VectorStore | None = None,
        settings: Settings | None = None,
        default_strategy: RerankStrategy = RerankStrategy.HEURISTIC,
        rerank_weights: RerankWeights | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._vector_store = vector_store
        self.default_strategy = default_strategy
        self.rerank_weights = rerank_weights or RerankWeights()

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = get_vector_store()
        return self._vector_store

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: MetadataFilter | None = None,
        score_threshold: float | None = None,
        strategy: RerankStrategy | None = None,
        fetch_multiplier: int = DEFAULT_FETCH_MULTIPLIER,
        lambda_mult: float = 0.6,
        post_filter: bool = True,
    ) -> RetrievalResult:
        """Run semantic retrieval with optional metadata filtering and reranking."""
        if not query or not query.strip():
            raise RetrievalError("query must not be empty")

        cleaned = query.strip()
        k = top_k or self.settings.RETRIEVER_TOP_K
        if k < 1:
            raise RetrievalError("top_k must be a positive integer")
        k = min(k, MAX_CANDIDATES)

        active_strategy = strategy or self.default_strategy
        threshold = (
            self.settings.RETRIEVER_SCORE_THRESHOLD
            if score_threshold is None
            else score_threshold
        )

        where = filters.to_chroma_where() if filters else None
        where_document = filters.to_chroma_where_document() if filters else None
        started = time.perf_counter()

        try:
            candidates = self.vector_store.similarity_search(
                cleaned,
                top_k=min(MAX_CANDIDATES, k * max(1, fetch_multiplier)),
                where=where,
                where_document=where_document,
                score_threshold=threshold,
                fetch_multiplier=1,
            )
        except VectorStoreError as exc:
            logger.error("retrieval failed", extra={"error": str(exc)})
            raise RetrievalError(str(exc)) from exc

        examined = len(candidates)

        if post_filter and filters is not None and not filters.is_empty():
            candidates = apply_filter(candidates, filters)

        hits = rerank(
            cleaned,
            candidates,
            strategy=active_strategy,
            top_k=k,
            weights=self.rerank_weights,
            lambda_mult=lambda_mult,
            settings=self.settings,
        )

        result = RetrievalResult(
            query=cleaned,
            hits=hits,
            candidates_examined=examined,
            filtered_out=max(0, examined - len(hits)),
            top_k=k,
            strategy=str(active_strategy),
            filters=filters.describe() if filters else {},
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )

        logger.info(
            "retrieval complete",
            extra={
                "top_k": k,
                "strategy": str(active_strategy),
                "candidates": examined,
                "returned": len(hits),
                "top_score": result.top_score,
                "filtered": bool(where),
                "duration_ms": result.duration_ms,
            },
        )
        return result

    async def aretrieve(self, query: str, **kwargs: Any) -> RetrievalResult:
        """Async wrapper running retrieval on a worker thread."""
        import asyncio

        return await asyncio.to_thread(lambda: self.retrieve(query, **kwargs))

    def retrieve_by_department(
        self, query: str, department: str, **kwargs: Any
    ) -> RetrievalResult:
        """Convenience helper scoping retrieval to a single department."""
        return self.retrieve(query, filters=MetadataFilter(department=[department]), **kwargs)

    def retrieve_by_warehouse(
        self, query: str, warehouse: str, **kwargs: Any
    ) -> RetrievalResult:
        """Convenience helper scoping retrieval to a single warehouse."""
        return self.retrieve(query, filters=MetadataFilter(warehouse=[warehouse]), **kwargs)

    def retrieve_by_supplier(
        self, query: str, supplier: str, **kwargs: Any
    ) -> RetrievalResult:
        """Convenience helper scoping retrieval to a single supplier."""
        return self.retrieve(query, filters=MetadataFilter(supplier=[supplier]), **kwargs)

    def multi_query_retrieve(
        self,
        queries: Sequence[str],
        *,
        top_k: int | None = None,
        filters: MetadataFilter | None = None,
        strategy: RerankStrategy | None = None,
        **kwargs: Any,
    ) -> RetrievalResult:
        """Fuse results from several query rewrites, keeping the best score per chunk."""
        if not queries:
            raise RetrievalError("at least one query is required")

        k = top_k or self.settings.RETRIEVER_TOP_K
        merged: dict[str, SearchHit] = {}
        examined = 0

        for sub_query in queries:
            partial = self.retrieve(
                sub_query,
                top_k=k,
                filters=filters,
                strategy=RerankStrategy.NONE,
                **kwargs,
            )
            examined += partial.candidates_examined
            for hit in partial.hits:
                existing = merged.get(hit.chunk_id)
                if existing is None or hit.score > existing.score:
                    merged[hit.chunk_id] = hit

        fused = rerank(
            queries[0],
            list(merged.values()),
            strategy=strategy or self.default_strategy,
            top_k=k,
            weights=self.rerank_weights,
            settings=self.settings,
        )
        return RetrievalResult(
            query=queries[0],
            hits=fused,
            candidates_examined=examined,
            filtered_out=max(0, len(merged) - len(fused)),
            top_k=k,
            strategy=str(strategy or self.default_strategy),
            filters=filters.describe() if filters else {},
        )

    def facets(self, key: str) -> list[str]:
        """Distinct values available for a metadata key, e.g. ``warehouse``."""
        return self.vector_store.distinct_values(key)

    def stats(self) -> dict[str, Any]:
        """Retriever and vector store configuration for admin endpoints."""
        return {
            **self.vector_store.stats(),
            "default_top_k": self.settings.RETRIEVER_TOP_K,
            "score_threshold": self.settings.RETRIEVER_SCORE_THRESHOLD,
            "default_strategy": str(self.default_strategy),
        }


class NovaCartLangChainRetriever(BaseRetriever):
    """Adapter exposing :class:`Retriever` to LangChain chains."""

    retriever: Retriever = PydanticField(...)
    top_k: int | None = PydanticField(default=None)
    filters: MetadataFilter | None = PydanticField(default=None)
    strategy: RerankStrategy = PydanticField(default=RerankStrategy.HEURISTIC)

    model_config = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[LCDocument]:
        result = self.retriever.retrieve(
            query, top_k=self.top_k, filters=self.filters, strategy=self.strategy
        )
        return result.to_langchain()


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    """Return the process-wide retriever instance."""
    return Retriever()


def retrieve(
    query: str,
    *,
    top_k: int | None = None,
    filters: MetadataFilter | None = None,
    strategy: RerankStrategy | None = None,
    **kwargs: Any,
) -> RetrievalResult:
    """Module-level convenience wrapper around the shared retriever."""
    return get_retriever().retrieve(
        query, top_k=top_k, filters=filters, strategy=strategy, **kwargs
    )


__all__ = [
    "DEFAULT_FETCH_MULTIPLIER",
    "NovaCartLangChainRetriever",
    "RetrievalError",
    "RetrievalResult",
    "Retriever",
    "get_retriever",
    "retrieve",
]