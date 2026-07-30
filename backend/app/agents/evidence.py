"""Evidence management for the NovaCart reasoning engine.

Merges retrieval results from multiple sub-queries, removes duplicate and
near-duplicate passages, detects contradictions between sources, computes a
calibrated confidence score and emits structured citations. When the evidence
is too thin or too conflicted, the bundle reports insufficiency so the answer
layer can return an explicit statement of uncertainty.
"""

from __future__ import annotations

import hashlib
import math
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Any, Final, Self

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from app.core.logging import get_logger
from app.retrieval.metadata_filter import parse_date
from app.retrieval.vectorstore import SearchHit

logger = get_logger(__name__)

MIN_EVIDENCE_ITEMS: Final[int] = 1
MIN_CONFIDENCE_SCORE: Final[float] = 0.35
MIN_TOP_SCORE: Final[float] = 0.30
NEAR_DUPLICATE_THRESHOLD: Final[float] = 0.88
CONTRADICTION_SIMILARITY_FLOOR: Final[float] = 0.55

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+")
_NUMBER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(%|percent|usd|inr|eur|hours?|hrs?|days?|months?|years?|kg|g|mm|cm|units?)?",
    re.IGNORECASE,
)
_NEGATION_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(not|no|never|cannot|can't|won't|isn't|aren't|doesn't|don't|without|excluded|ineligible|unavailable|discontinued)\b",
    re.IGNORECASE,
)
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "of", "in",
        "on", "at", "to", "for", "with", "and", "or", "but", "if", "as", "by", "from",
        "that", "this", "these", "those", "it", "its", "we", "you", "they", "our", "your",
    }
)
_POLARITY_PAIRS: Final[tuple[tuple[str, str], ...]] = (
    ("in stock", "out of stock"),
    ("available", "unavailable"),
    ("eligible", "ineligible"),
    ("refundable", "non-refundable"),
    ("supported", "unsupported"),
    ("active", "discontinued"),
    ("included", "excluded"),
    ("allowed", "prohibited"),
)


class ConfidenceLevel(StrEnum):
    """Qualitative confidence band derived from the numeric score."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INSUFFICIENT = "insufficient_evidence"


class ContradictionType(StrEnum):
    """Category of detected disagreement between two passages."""

    NUMERIC = "numeric"
    NEGATION = "negation"
    POLARITY = "polarity"
    TEMPORAL = "temporal"


class Citation(BaseModel):
    """Structured, user-facing citation for a single evidence passage."""

    index: Annotated[int, Field(ge=1, description="1-based citation marker, e.g. [1].")]
    chunk_id: Annotated[str, Field(min_length=1, max_length=160)]
    document_id: Annotated[str, Field(min_length=1, max_length=128)]
    title: Annotated[str, Field(min_length=1, max_length=512)]
    snippet: Annotated[str, Field(min_length=1, max_length=2_000)]
    score: Annotated[float, Field(ge=0.0, le=1.0)]
    document_type: Annotated[str | None, Field(default=None, max_length=64)] = None
    source_uri: Annotated[str | None, Field(default=None, max_length=2_048)] = None
    page: Annotated[int | None, Field(default=None, ge=1)] = None
    department: Annotated[str | None, Field(default=None, max_length=128)] = None
    warehouse: Annotated[str | None, Field(default=None, max_length=128)] = None
    supplier: Annotated[str | None, Field(default=None, max_length=128)] = None
    dated: Annotated[str | None, Field(default=None, max_length=64)] = None

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    @property
    def marker(self) -> str:
        return f"[{self.index}]"


class Contradiction(BaseModel):
    """A detected disagreement between two pieces of evidence."""

    type: ContradictionType
    left_chunk_id: str
    right_chunk_id: str
    left_citation: Annotated[int, Field(ge=1)]
    right_citation: Annotated[int, Field(ge=1)]
    description: Annotated[str, Field(min_length=1, max_length=1_000)]
    severity: Annotated[float, Field(ge=0.0, le=1.0)] = 0.5

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class EvidenceItem(BaseModel):
    """A merged, deduplicated passage supporting an answer."""

    chunk_id: Annotated[str, Field(min_length=1, max_length=160)]
    document_id: Annotated[str, Field(min_length=1, max_length=128)]
    content: Annotated[str, Field(min_length=1, max_length=32_000)]
    score: Annotated[float, Field(ge=0.0, le=1.0)]
    rank: Annotated[int, Field(ge=1)] = 1
    support_count: Annotated[int, Field(ge=1, le=100)] = 1
    matched_queries: Annotated[list[str], Field(default_factory=list, max_length=10)]
    duplicate_of: Annotated[list[str], Field(default_factory=list, max_length=25)]
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    @property
    def title(self) -> str:
        return str(self.metadata.get("title") or self.document_id)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def content_hash(self) -> str:
        return hashlib.sha256(normalize_for_comparison(self.content).encode("utf-8")).hexdigest()

    def snippet(self, length: int = 400) -> str:
        text = self.content.strip()
        return text if len(text) <= length else text[: length - 1].rstrip() + "…"

    def to_citation(self, index: int) -> Citation:
        metadata = self.metadata
        page = metadata.get("page")
        dated = metadata.get("updated_at") or metadata.get("created_at") or metadata.get("modified_at")
        return Citation(
            index=index,
            chunk_id=self.chunk_id,
            document_id=self.document_id,
            title=self.title[:512],
            snippet=self.snippet(),
            score=round(self.score, 6),
            document_type=str(metadata["document_type"]) if metadata.get("document_type") else None,
            source_uri=str(metadata["source_uri"]) if metadata.get("source_uri") else None,
            page=int(page) if isinstance(page, (int, float)) and page >= 1 else None,
            department=str(metadata["department"]) if metadata.get("department") else None,
            warehouse=str(metadata["warehouse"]) if metadata.get("warehouse") else None,
            supplier=str(metadata["supplier"]) if metadata.get("supplier") else None,
            dated=str(dated)[:64] if dated else None,
        )

    @classmethod
    def from_hit(cls, hit: SearchHit, *, query: str | None = None) -> EvidenceItem:
        return cls(
            chunk_id=hit.chunk_id,
            document_id=hit.document_id,
            content=hit.content,
            score=hit.score,
            rank=max(1, hit.rank),
            matched_queries=[query] if query else [],
            metadata=dict(hit.metadata),
        )


class EvidenceBundle(BaseModel):
    """The complete evidence set backing a single answer."""

    query: Annotated[str, Field(min_length=1, max_length=4_000)]
    items: Annotated[list[EvidenceItem], Field(default_factory=list, max_length=50)]
    citations: Annotated[list[Citation], Field(default_factory=list, max_length=50)]
    contradictions: Annotated[list[Contradiction], Field(default_factory=list, max_length=50)]
    confidence_score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    confidence_level: ConfidenceLevel = ConfidenceLevel.INSUFFICIENT
    sufficient: bool = False
    duplicates_removed: Annotated[int, Field(ge=0)] = 0
    candidates_considered: Annotated[int, Field(ge=0)] = 0
    documents_covered: Annotated[int, Field(ge=0)] = 0
    uncertainty_reason: Annotated[str | None, Field(default=None, max_length=1_000)] = None

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    @model_validator(mode="after")
    def _sync_counts(self) -> Self:
        object.__setattr__(
            self, "documents_covered", len({item.document_id for item in self.items})
        )
        return self

    @property
    def is_empty(self) -> bool:
        return not self.items

    @property
    def top_score(self) -> float | None:
        return max((item.score for item in self.items), default=None)

    @property
    def has_contradictions(self) -> bool:
        return bool(self.contradictions)

    def context_block(self, *, max_chars: int = 12_000, snippet_chars: int = 1_500) -> str:
        """Render numbered, citation-aligned context for the generation prompt."""
        blocks: list[str] = []
        used = 0
        for citation, item in zip(self.citations, self.items):
            body = item.content.strip()
            if len(body) > snippet_chars:
                body = body[: snippet_chars - 1].rstrip() + "…"
            header_parts = [f"{citation.marker} {citation.title}"]
            for label, value in (
                ("type", citation.document_type),
                ("department", citation.department),
                ("warehouse", citation.warehouse),
                ("supplier", citation.supplier),
                ("dated", citation.dated),
                ("page", citation.page),
            ):
                if value:
                    header_parts.append(f"{label}={value}")
            block = f"{' | '.join(str(p) for p in header_parts)}\n{body}"
            if used + len(block) > max_chars:
                break
            blocks.append(block)
            used += len(block) + 6
        return "\n\n---\n\n".join(blocks)

    def contradiction_notes(self) -> str:
        """Human-readable summary of conflicts, injected into the prompt."""
        if not self.contradictions:
            return ""
        return "\n".join(
            f"- [{c.left_citation}] vs [{c.right_citation}] ({c.type}): {c.description}"
            for c in self.contradictions
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "evidence_count": len(self.items),
            "documents_covered": self.documents_covered,
            "candidates_considered": self.candidates_considered,
            "duplicates_removed": self.duplicates_removed,
            "confidence_score": round(self.confidence_score, 4),
            "confidence_level": str(self.confidence_level),
            "sufficient": self.sufficient,
            "contradictions": len(self.contradictions),
            "top_score": self.top_score,
            "uncertainty_reason": self.uncertainty_reason,
        }


# ---------------------------------------------------------------------- #
# Text utilities
# ---------------------------------------------------------------------- #
def normalize_for_comparison(text: str) -> str:
    """Lowercase, strip punctuation and collapse whitespace for hashing."""
    return " ".join(_TOKEN_RE.findall(text.lower()))


def _token_set(text: str) -> set[str]:
    return {token for token in _TOKEN_RE.findall(text.lower()) if token not in _STOPWORDS}


def jaccard_similarity(left: str, right: str) -> float:
    """Token-level Jaccard similarity between two passages."""
    left_tokens, right_tokens = _token_set(left), _token_set(right)
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    return intersection / union if union else 0.0


def containment_similarity(left: str, right: str) -> float:
    """Fraction of the shorter passage's tokens contained in the longer one."""
    left_tokens, right_tokens = _token_set(left), _token_set(right)
    if not left_tokens or not right_tokens:
        return 0.0
    smaller = left_tokens if len(left_tokens) <= len(right_tokens) else right_tokens
    return len(left_tokens & right_tokens) / len(smaller)


# ---------------------------------------------------------------------- #
# Merge and deduplicate
# ---------------------------------------------------------------------- #
def merge_hits(
    results: Iterable[tuple[str, Sequence[SearchHit]]],
) -> list[EvidenceItem]:
    """Merge hits from several sub-queries, keeping the best score per chunk."""
    merged: dict[str, EvidenceItem] = {}

    for query, hits in results:
        for hit in hits:
            existing = merged.get(hit.chunk_id)
            if existing is None:
                merged[hit.chunk_id] = EvidenceItem.from_hit(hit, query=query)
                continue
            existing.support_count = min(100, existing.support_count + 1)
            if query and query not in existing.matched_queries and len(existing.matched_queries) < 10:
                existing.matched_queries.append(query)
            if hit.score > existing.score:
                existing.score = hit.score
                existing.metadata = {**existing.metadata, **hit.metadata}

    return sorted(merged.values(), key=lambda item: item.score, reverse=True)


def deduplicate(
    items: Sequence[EvidenceItem],
    *,
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> tuple[list[EvidenceItem], int]:
    """Remove exact and near-duplicate passages, folding them into the survivor."""
    survivors: list[EvidenceItem] = []
    seen_hashes: dict[str, EvidenceItem] = {}
    removed = 0

    for item in sorted(items, key=lambda entry: entry.score, reverse=True):
        digest = item.content_hash
        exact = seen_hashes.get(digest)
        if exact is not None:
            removed += 1
            if item.chunk_id not in exact.duplicate_of and len(exact.duplicate_of) < 25:
                exact.duplicate_of.append(item.chunk_id)
            exact.support_count = min(100, exact.support_count + 1)
            continue

        near = next(
            (
                survivor
                for survivor in survivors
                if max(
                    jaccard_similarity(survivor.content, item.content),
                    containment_similarity(survivor.content, item.content),
                )
                >= threshold
            ),
            None,
        )
        if near is not None:
            removed += 1
            if item.chunk_id not in near.duplicate_of and len(near.duplicate_of) < 25:
                near.duplicate_of.append(item.chunk_id)
            near.support_count = min(100, near.support_count + 1)
            continue

        seen_hashes[digest] = item
        survivors.append(item)

    for position, item in enumerate(survivors, start=1):
        item.rank = position

    if removed:
        logger.debug("removed duplicate evidence", extra={"removed": removed})
    return survivors, removed


# ---------------------------------------------------------------------- #
# Contradiction detection
# ---------------------------------------------------------------------- #
def _extract_numbers(text: str) -> dict[str, set[float]]:
    """Group numeric mentions by their unit so like is compared with like."""
    grouped: dict[str, set[float]] = defaultdict(set)
    for match in _NUMBER_RE.finditer(text):
        raw, unit = match.group(1), (match.group(2) or "").lower().rstrip("s")
        if not unit:
            continue
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        canonical = {"percent": "%", "hr": "hour"}.get(unit, unit)
        grouped[canonical].add(value)
    return grouped


def _document_date(metadata: dict[str, Any]) -> datetime | None:
    raw = metadata.get("updated_at") or metadata.get("created_at") or metadata.get("modified_at")
    if raw is None:
        return None
    try:
        return (
            datetime.fromtimestamp(float(raw), tz=timezone.utc)
            if isinstance(raw, (int, float))
            else parse_date(str(raw))
        )
    except Exception:
        return None


def detect_contradictions(
    items: Sequence[EvidenceItem],
    *,
    similarity_floor: float = CONTRADICTION_SIMILARITY_FLOOR,
    max_pairs: int = 200,
) -> list[Contradiction]:
    """Flag pairs of passages that discuss the same topic but disagree.

    Only passages that are topically similar are compared, so unrelated facts
    are not spuriously reported as conflicts.
    """
    contradictions: list[Contradiction] = []
    compared = 0

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if compared >= max_pairs:
                break
            compared += 1

            left, right = items[i], items[j]
            if left.document_id == right.document_id:
                continue

            topical = jaccard_similarity(left.content, right.content)
            if topical < similarity_floor:
                continue

            left_numbers = _extract_numbers(left.content)
            right_numbers = _extract_numbers(right.content)
            for unit in set(left_numbers) & set(right_numbers):
                left_values, right_values = left_numbers[unit], right_numbers[unit]
                if left_values & right_values:
                    continue
                delta = abs(max(left_values) - max(right_values))
                scale = max(abs(max(left_values)), abs(max(right_values)), 1.0)
                if delta / scale < 0.10:
                    continue
                contradictions.append(
                    Contradiction(
                        type=ContradictionType.NUMERIC,
                        left_chunk_id=left.chunk_id,
                        right_chunk_id=right.chunk_id,
                        left_citation=i + 1,
                        right_citation=j + 1,
                        description=(
                            f"Conflicting {unit} values: "
                            f"{sorted(left_values)} vs {sorted(right_values)}."
                        ),
                        severity=round(min(1.0, delta / scale), 4),
                    )
                )
                break

            left_lower, right_lower = left.content.lower(), right.content.lower()
            for positive, negative in _POLARITY_PAIRS:
                left_has = positive in left_lower, negative in left_lower
                right_has = positive in right_lower, negative in right_lower
                if (left_has[0] and right_has[1]) or (left_has[1] and right_has[0]):
                    contradictions.append(
                        Contradiction(
                            type=ContradictionType.POLARITY,
                            left_chunk_id=left.chunk_id,
                            right_chunk_id=right.chunk_id,
                            left_citation=i + 1,
                            right_citation=j + 1,
                            description=f"Opposing statements regarding '{positive}' / '{negative}'.",
                            severity=0.7,
                        )
                    )
                    break

            left_negated = bool(_NEGATION_RE.search(left.content))
            right_negated = bool(_NEGATION_RE.search(right.content))
            if left_negated != right_negated and topical >= similarity_floor + 0.15:
                contradictions.append(
                    Contradiction(
                        type=ContradictionType.NEGATION,
                        left_chunk_id=left.chunk_id,
                        right_chunk_id=right.chunk_id,
                        left_citation=i + 1,
                        right_citation=j + 1,
                        description=(
                            "Highly similar passages differ in negation; one asserts what the "
                            "other denies."
                        ),
                        severity=0.6,
                    )
                )

            left_date, right_date = _document_date(left.metadata), _document_date(right.metadata)
            if left_date and right_date:
                gap_days = abs((left_date - right_date).days)
                if gap_days > 365 and topical >= similarity_floor + 0.15:
                    contradictions.append(
                        Contradiction(
                            type=ContradictionType.TEMPORAL,
                            left_chunk_id=left.chunk_id,
                            right_chunk_id=right.chunk_id,
                            left_citation=i + 1,
                            right_citation=j + 1,
                            description=(
                                f"Sources describe the same topic but are {gap_days} days apart; "
                                "the older one may be superseded."
                            ),
                            severity=round(min(1.0, gap_days / 1_460), 4),
                        )
                    )

    unique: dict[tuple[str, str, str], Contradiction] = {}
    for contradiction in contradictions:
        key = (contradiction.left_chunk_id, contradiction.right_chunk_id, str(contradiction.type))
        unique.setdefault(key, contradiction)

    result = sorted(unique.values(), key=lambda c: c.severity, reverse=True)[:50]
    if result:
        logger.info("detected contradictions in evidence", extra={"count": len(result)})
    return result


# ---------------------------------------------------------------------- #
# Confidence
# ---------------------------------------------------------------------- #
def compute_confidence(
    items: Sequence[EvidenceItem],
    contradictions: Sequence[Contradiction],
    *,
    expected_k: int = 5,
) -> tuple[float, ConfidenceLevel, str | None]:
    """Blend retrieval strength, corroboration and conflict into a score.

    Returns the numeric score, its qualitative band and — when the evidence is
    insufficient — a plain-language reason to surface to the user.
    """
    if not items:
        return 0.0, ConfidenceLevel.INSUFFICIENT, "No relevant documents were retrieved for this question."

    scores = [item.score for item in items]
    top_score = max(scores)
    mean_score = statistics.fmean(scores)

    coverage = min(1.0, len(items) / max(1, expected_k))
    source_diversity = min(1.0, len({item.document_id for item in items}) / 3.0)
    corroboration = min(1.0, statistics.fmean([item.support_count for item in items]) / 2.0)
    margin = (
        min(1.0, (scores[0] - statistics.fmean(scores[1:])) * 2.0)
        if len(scores) > 1
        else 0.5
    )

    base = (
        0.35 * top_score
        + 0.20 * mean_score
        + 0.15 * coverage
        + 0.12 * source_diversity
        + 0.10 * corroboration
        + 0.08 * max(0.0, margin)
    )

    penalty = 0.0
    if contradictions:
        severity = statistics.fmean([c.severity for c in contradictions])
        penalty = min(0.45, 0.15 + 0.30 * severity * math.log1p(len(contradictions)) / math.log(4))

    score = round(max(0.0, min(1.0, base - penalty)), 6)

    reason: str | None = None
    if len(items) < MIN_EVIDENCE_ITEMS or top_score < MIN_TOP_SCORE:
        level = ConfidenceLevel.INSUFFICIENT
        reason = (
            "The retrieved passages are only weakly related to the question "
            f"(best relevance {top_score:.2f})."
        )
    elif score < MIN_CONFIDENCE_SCORE:
        level = ConfidenceLevel.INSUFFICIENT
        reason = (
            "The available evidence is too sparse or too conflicted to support a reliable answer."
            if contradictions
            else "The available evidence is too sparse to support a reliable answer."
        )
    elif score >= 0.75 and not contradictions:
        level = ConfidenceLevel.HIGH
    elif score >= 0.55:
        level = ConfidenceLevel.MEDIUM
    else:
        level = ConfidenceLevel.LOW

    return score, level, reason


def build_citations(items: Sequence[EvidenceItem]) -> list[Citation]:
    """Produce 1-based structured citations aligned with the evidence order."""
    return [item.to_citation(index) for index, item in enumerate(items, start=1)]


def assemble_evidence(
    query: str,
    results: Iterable[tuple[str, Sequence[SearchHit]]],
    *,
    max_items: int = 8,
    expected_k: int = 5,
    dedupe_threshold: float = NEAR_DUPLICATE_THRESHOLD,
    detect_conflicts: bool = True,
) -> EvidenceBundle:
    """Run the full evidence pipeline: merge, dedupe, conflict-check, score, cite."""
    pairs = list(results)
    merged = merge_hits(pairs)
    candidates = len(merged)

    deduped, removed = deduplicate(merged, threshold=dedupe_threshold)
    selected = deduped[: max(1, max_items)]
    for position, item in enumerate(selected, start=1):
        item.rank = position

    contradictions = detect_contradictions(selected) if detect_conflicts else []
    score, level, reason = compute_confidence(selected, contradictions, expected_k=expected_k)
    citations = build_citations(selected)
    sufficient = level is not ConfidenceLevel.INSUFFICIENT and bool(selected)

    bundle = EvidenceBundle(
        query=query,
        items=selected,
        citations=citations,
        contradictions=contradictions,
        confidence_score=score,
        confidence_level=level,
        sufficient=sufficient,
        duplicates_removed=removed,
        candidates_considered=candidates,
        uncertainty_reason=reason,
    )

    logger.info("assembled evidence", extra=bundle.as_dict())
    return bundle


def frequent_terms(items: Sequence[EvidenceItem], *, limit: int = 10) -> list[str]:
    """Most common content-bearing terms across the evidence, for highlighting."""
    counter: Counter[str] = Counter()
    for item in items:
        counter.update(_token_set(item.content))
    return [term for term, _ in counter.most_common(limit)]


__all__ = [
    "CONTRADICTION_SIMILARITY_FLOOR",
    "MIN_CONFIDENCE_SCORE",
    "MIN_EVIDENCE_ITEMS",
    "MIN_TOP_SCORE",
    "NEAR_DUPLICATE_THRESHOLD",
    "Citation",
    "ConfidenceLevel",
    "Contradiction",
    "ContradictionType",
    "EvidenceBundle",
    "EvidenceItem",
    "assemble_evidence",
    "build_citations",
    "compute_confidence",
    "containment_similarity",
    "deduplicate",
    "detect_contradictions",
    "frequent_terms",
    "jaccard_similarity",
    "merge_hits",
    "normalize_for_comparison",
]