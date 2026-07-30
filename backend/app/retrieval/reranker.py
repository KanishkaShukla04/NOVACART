"""Reranking for NovaCart Intelligence retrieval.

Reorders candidate hits after the vector search. Provides three strategies:
a dependency-free lexical/heuristic reranker (default), an optional
cross-encoder reranker, and Maximal Marginal Relevance for diversification.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.ingestion.embeddings import cosine_similarity, get_embedder
from app.retrieval.metadata_filter import parse_date
from app.retrieval.vectorstore import SearchHit

if TYPE_CHECKING:  # pragma: no cover
    from sentence_transformers import CrossEncoder

logger = get_logger(__name__)

DEFAULT_CROSS_ENCODER: Final[str] = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+")
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "of", "in", "on",
        "at", "to", "for", "with", "and", "or", "but", "if", "as", "by", "from",
        "that", "this", "these", "those", "it", "its", "what", "which", "who", "how",
        "do", "does", "did", "can", "could", "should", "would", "will", "we", "you",
    }
)


class RerankStrategy(StrEnum):
    """Available reranking strategies."""

    NONE = "none"
    HEURISTIC = "heuristic"
    CROSS_ENCODER = "cross_encoder"
    MMR = "mmr"


@dataclass(slots=True)
class RerankWeights:
    """Relative contribution of each heuristic signal to the final score."""

    semantic: float = 0.60
    lexical: float = 0.20
    metadata: float = 0.10
    recency: float = 0.10

    def normalized(self) -> RerankWeights:
        total = self.semantic + self.lexical + self.metadata + self.recency
        if total <= 0:
            raise ValueError("rerank weights must sum to a positive value")
        return RerankWeights(
            semantic=self.semantic / total,
            lexical=self.lexical / total,
            metadata=self.metadata / total,
            recency=self.recency / total,
        )


def _tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN_RE.findall(text.lower()) if token not in _STOPWORDS]


def lexical_overlap(query: str, content: str) -> float:
    """Term-frequency weighted overlap between a query and a passage, in ``[0, 1]``."""
    query_tokens = _tokenize(query)
    if not query_tokens:
        return 0.0

    content_counts = Counter(_tokenize(content))
    if not content_counts:
        return 0.0

    matched = sum(1 for token in set(query_tokens) if content_counts[token] > 0)
    coverage = matched / len(set(query_tokens))
    density = sum(content_counts[token] for token in set(query_tokens))
    saturation = density / (density + 4.0)
    return round(0.7 * coverage + 0.3 * saturation, 6)


def phrase_bonus(query: str, content: str) -> float:
    """Reward exact phrase containment of bigrams from the query."""
    tokens = _tokenize(query)
    if len(tokens) < 2:
        return 0.0
    lowered = content.lower()
    bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
    hits = sum(1 for bigram in bigrams if bigram in lowered)
    return round(min(1.0, hits / len(bigrams)), 6)


def metadata_quality(metadata: dict[str, Any]) -> float:
    """Score a hit by how complete and authoritative its provenance is."""
    score = 0.0
    for key, weight in (
        ("title", 0.20),
        ("source_uri", 0.15),
        ("department", 0.10),
        ("warehouse", 0.10),
        ("supplier", 0.10),
        ("document_type", 0.10),
        ("sku", 0.10),
    ):
        if metadata.get(key):
            score += weight

    rating = metadata.get("rating")
    if isinstance(rating, (int, float)):
        score += 0.15 * min(1.0, float(rating) / 5.0)

    return round(min(1.0, score), 6)


def recency_score(metadata: dict[str, Any], *, half_life_days: float = 180.0) -> float:
    """Exponential decay on document age; neutral (0.5) when no date is present."""
    raw = (
        metadata.get("updated_at")
        or metadata.get("created_at")
        or metadata.get("modified_at")
    )
    if raw is None:
        return 0.5
    try:
        stamp = (
            datetime.fromtimestamp(float(raw), tz=timezone.utc)
            if isinstance(raw, (int, float))
            else parse_date(str(raw))
        )
    except Exception:
        return 0.5

    age_days = max(0.0, (datetime.now(tz=timezone.utc) - stamp).total_seconds() / 86_400.0)
    return round(math.exp(-math.log(2) * age_days / max(1.0, half_life_days)), 6)


def heuristic_rerank(
    query: str,
    hits: Sequence[SearchHit],
    *,
    top_k: int | None = None,
    weights: RerankWeights | None = None,
) -> list[SearchHit]:
    """Blend semantic, lexical, metadata and recency signals into a new ranking."""
    if not hits:
        return []

    active = (weights or RerankWeights()).normalized()
    scored: list[SearchHit] = []

    for hit in hits:
        lexical = lexical_overlap(query, hit.content)
        lexical = min(1.0, lexical + 0.15 * phrase_bonus(query, hit.content))
        combined = (
            active.semantic * hit.score
            + active.lexical * lexical
            + active.metadata * metadata_quality(hit.metadata)
            + active.recency * recency_score(hit.metadata)
        )
        hit.metadata = {
            **hit.metadata,
            "rerank_semantic": round(hit.score, 6),
            "rerank_lexical": round(lexical, 6),
            "rerank_score": round(combined, 6),
        }
        hit.score = round(min(1.0, max(0.0, combined)), 6)
        scored.append(hit)

    scored.sort(key=lambda item: item.score, reverse=True)
    for position, hit in enumerate(scored, start=1):
        hit.rank = position

    return scored[:top_k] if top_k else scored


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str, device: str) -> "CrossEncoder":
    from sentence_transformers import CrossEncoder

    started = time.perf_counter()
    model = CrossEncoder(model_name, device=device, max_length=512)
    logger.info(
        "loaded cross-encoder",
        extra={"model": model_name, "device": device, "load_seconds": round(time.perf_counter() - started, 3)},
    )
    return model


def cross_encoder_rerank(
    query: str,
    hits: Sequence[SearchHit],
    *,
    top_k: int | None = None,
    model_name: str = DEFAULT_CROSS_ENCODER,
    settings: Settings | None = None,
    fallback: bool = True,
) -> list[SearchHit]:
    """Rerank with a cross-encoder, falling back to the heuristic on failure."""
    if not hits:
        return []

    cfg = settings or get_settings()
    try:
        model = _load_cross_encoder(model_name, cfg.EMBEDDING_DEVICE)
        raw_scores = model.predict(
            [(query, hit.content) for hit in hits], show_progress_bar=False
        )
    except Exception as exc:
        logger.warning(
            "cross-encoder rerank failed",
            extra={"model": model_name, "error": str(exc)},
        )
        if not fallback:
            raise
        return heuristic_rerank(query, hits, top_k=top_k)

    for hit, raw in zip(hits, raw_scores):
        normalized = 1.0 / (1.0 + math.exp(-float(raw)))
        hit.metadata = {
            **hit.metadata,
            "rerank_semantic": round(hit.score, 6),
            "cross_encoder_logit": round(float(raw), 6),
            "rerank_score": round(normalized, 6),
        }
        hit.score = round(normalized, 6)

    ordered = sorted(hits, key=lambda item: item.score, reverse=True)
    for position, hit in enumerate(ordered, start=1):
        hit.rank = position
    return ordered[:top_k] if top_k else list(ordered)


def mmr_rerank(
    query: str,
    hits: Sequence[SearchHit],
    *,
    top_k: int | None = None,
    lambda_mult: float = 0.6,
) -> list[SearchHit]:
    """Maximal Marginal Relevance — trade relevance against result diversity."""
    if not hits:
        return []
    if not 0.0 <= lambda_mult <= 1.0:
        raise ValueError("lambda_mult must lie within [0, 1]")

    limit = top_k or len(hits)
    embedder = get_embedder()

    try:
        query_vector = embedder.embed_query(query)
        vectors = embedder.embed_documents([hit.content for hit in hits])
    except Exception as exc:
        logger.warning("MMR embedding failed; falling back to heuristic", extra={"error": str(exc)})
        return heuristic_rerank(query, hits, top_k=top_k)

    remaining = list(range(len(hits)))
    selected: list[int] = []

    while remaining and len(selected) < limit:
        best_index, best_value = remaining[0], -math.inf
        for index in remaining:
            relevance = cosine_similarity(query_vector, vectors[index])
            redundancy = max(
                (cosine_similarity(vectors[index], vectors[chosen]) for chosen in selected),
                default=0.0,
            )
            value = lambda_mult * relevance - (1.0 - lambda_mult) * redundancy
            if value > best_value:
                best_index, best_value = index, value
        selected.append(best_index)
        remaining.remove(best_index)

    ordered: list[SearchHit] = []
    for position, index in enumerate(selected, start=1):
        hit = hits[index]
        hit.rank = position
        hit.metadata = {**hit.metadata, "mmr_lambda": lambda_mult}
        ordered.append(hit)
    return ordered


def rerank(
    query: str,
    hits: Sequence[SearchHit],
    *,
    strategy: RerankStrategy = RerankStrategy.HEURISTIC,
    top_k: int | None = None,
    weights: RerankWeights | None = None,
    lambda_mult: float = 0.6,
    cross_encoder_model: str = DEFAULT_CROSS_ENCODER,
    settings: Settings | None = None,
) -> list[SearchHit]:
    """Dispatch to the requested reranking strategy."""
    if not hits:
        return []

    started = time.perf_counter()
    if strategy is RerankStrategy.NONE:
        result = list(hits)[: top_k or len(hits)]
        for position, hit in enumerate(result, start=1):
            hit.rank = position
    elif strategy is RerankStrategy.CROSS_ENCODER:
        result = cross_encoder_rerank(
            query, hits, top_k=top_k, model_name=cross_encoder_model, settings=settings
        )
    elif strategy is RerankStrategy.MMR:
        result = mmr_rerank(query, hits, top_k=top_k, lambda_mult=lambda_mult)
    else:
        result = heuristic_rerank(query, hits, top_k=top_k, weights=weights)

    logger.debug(
        "reranked hits",
        extra={
            "strategy": str(strategy),
            "candidates": len(hits),
            "returned": len(result),
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        },
    )
    return result


__all__ = [
    "DEFAULT_CROSS_ENCODER",
    "RerankStrategy",
    "RerankWeights",
    "cross_encoder_rerank",
    "heuristic_rerank",
    "lexical_overlap",
    "metadata_quality",
    "mmr_rerank",
    "phrase_bonus",
    "recency_score",
    "rerank",
]