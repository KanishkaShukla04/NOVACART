"""Chat endpoint for NovaCart Intelligence.

Exposes the JWT-protected retrieval-augmented question answering pipeline.
Every response carries the generated answer, a confidence band, structured
citations, the distinct sources consulted and the wall-clock processing time.
"""

from __future__ import annotations

import time
import uuid
from typing import Annotated, Any, Final

from fastapi import APIRouter, Body, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, computed_field

from app.auth.dependencies import CurrentUser
from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.models.request_models import ChatRequest
from app.models.response_models import AnswerConfidence, EvidenceItem, FinishReason
from app.agents.evidence import Citation
from app.agents.reasoning import (
    ReasoningEngine,
    ReasoningError,
    ReasoningOutcome,
    get_reasoning_engine,
    new_session_id,
)
from app.retrieval.metadata_filter import FilterError, MetadataFilter
from app.retrieval.retriever import RetrievalError

logger = get_logger(__name__)

router = APIRouter(prefix="/chat", tags=["Chat"])

MAX_SOURCES: Final[int] = 25


class SourceUsed(BaseModel):
    """A distinct document that contributed evidence to the answer."""

    document_id: Annotated[str, Field(min_length=1, max_length=128)]
    title: Annotated[str, Field(min_length=1, max_length=512)]
    document_type: Annotated[str | None, Field(default=None, max_length=64)] 
    source_uri: Annotated[str | None, Field(default=None, max_length=2_048)] 
    department: Annotated[str | None, Field(default=None, max_length=128)]
    warehouse: Annotated[str | None, Field(default=None, max_length=128)] 
    supplier: Annotated[str | None, Field(default=None, max_length=128)] 
    dated: Annotated[str | None, Field(default=None, max_length=64)] 
    chunks_used: Annotated[int, Field(ge=1, le=100)] = 1
    citation_indices: Annotated[list[int], Field(default_factory=list, max_length=50)] 
    best_score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ContradictionNote(BaseModel):
    """A disagreement the engine detected between two cited sources."""

    type: Annotated[str, Field(max_length=32)]
    citations: Annotated[list[int], Field(min_length=2, max_length=2)]
    description: Annotated[str, Field(min_length=1, max_length=1_000)]
    severity: Annotated[float, Field(ge=0.0, le=1.0)]

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ChatAnswerResponse(BaseModel):
    """Public contract for ``POST /chat``."""

    message_id: Annotated[str, Field(min_length=1, max_length=64)]
    session_id: Annotated[str, Field(min_length=1, max_length=64)]
    request_id: Annotated[str | None, Field(default=None, max_length=64)] 

    answer: Annotated[str, Field(min_length=1, max_length=32_000)]
    confidence: AnswerConfidence
    confidence_score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    citations: Annotated[list[EvidenceItem], Field(default_factory=list, max_length=50)] 
    sources_used: Annotated[list[SourceUsed], Field(default_factory=list, max_length=MAX_SOURCES)] 
    processing_time: Annotated[float, Field(ge=0.0, description="End-to-end seconds.")] = 0.0

    grounded: bool = False
    finish_reason: FinishReason = FinishReason.STOP
    model: Annotated[str, Field(max_length=128)]
    retrieved_count: Annotated[int, Field(ge=0)] = 0
    duplicates_removed: Annotated[int, Field(ge=0)] = 0
    contradictions: Annotated[
        list[ContradictionNote], Field(default_factory=list, max_length=25)
    ] 
    uncertainty_reason: Annotated[str | None, Field(default=None, max_length=1_000)] 
    follow_up_questions: Annotated[list[str], Field(default_factory=list, max_length=5)] 
    trace: dict[str, Any] | None = Field(default=None)

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "message_id": "msg-3f1c8a90b2d47e65",
                    "session_id": "sess-9a1b2c3d4e5f6071",
                    "answer": "Returns are accepted within 30 days of delivery [1].",
                    "confidence": "high",
                    "confidence_score": 0.82,
                    "citations": [],
                    "sources_used": [],
                    "processing_time": 1.734,
                }
            ]
        },
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def citation_count(self) -> int:
        return len(self.citations)


def _build_sources(citations: list[Citation]) -> list[SourceUsed]:
    """Collapse per-chunk citations into one entry per distinct document."""
    grouped: dict[str, SourceUsed] = {}
    for citation in citations:
        existing = grouped.get(citation.document_id)
        if existing is None:
            grouped[citation.document_id] = SourceUsed(
                document_id=citation.document_id,
                title=citation.title,
                document_type=citation.document_type,
                source_uri=citation.source_uri,
                department=citation.department,
                warehouse=citation.warehouse,
                supplier=citation.supplier,
                dated=citation.dated,
                chunks_used=1,
                citation_indices=[citation.index],
                best_score=citation.score,
            )
            continue
        existing.chunks_used = min(100, existing.chunks_used + 1)
        if len(existing.citation_indices) < 50:
            existing.citation_indices.append(citation.index)
        existing.best_score = max(existing.best_score, citation.score)

    return sorted(grouped.values(), key=lambda s: s.best_score, reverse=True)[:MAX_SOURCES]


def _build_filters(request: ChatRequest) -> MetadataFilter | None:
    """Translate the request filter surface into a retrieval filter."""
    if request.filters is None:
        return None
    try:
        candidate = MetadataFilter(
            **request.filters.model_dump(exclude_none=True, exclude_defaults=True)
        )
    except (FilterError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid retrieval filters: {exc}",
        ) from exc
    return None if candidate.is_empty() else candidate


def _to_response(
    *,
    request: ChatRequest,
    outcome: ReasoningOutcome,
    engine: ReasoningEngine,
    session_id: str,
    request_id: str | None,
    elapsed: float,
    settings: Settings,
) -> ChatAnswerResponse:
    citations = engine.build_citations(outcome) if request.include_evidence else []
    bundle = outcome.bundle

    return ChatAnswerResponse(
        message_id=f"msg-{uuid.uuid4().hex[:16]}",
        session_id=session_id,
        request_id=request_id,
        answer=outcome.answer,
        confidence=outcome.confidence,
        confidence_score=round(bundle.confidence_score, 4),
        citations=citations,
        sources_used=_build_sources(bundle.citations),
        processing_time=round(elapsed, 4),
        grounded=outcome.grounded and bool(citations),
        finish_reason=outcome.finish_reason,
        model=settings.GEMINI_MODEL,
        retrieved_count=max(bundle.candidates_considered, len(bundle.items)),
        duplicates_removed=bundle.duplicates_removed,
        contradictions=[
            ContradictionNote(
                type=str(conflict.type),
                citations=[conflict.left_citation, conflict.right_citation],
                description=conflict.description,
                severity=conflict.severity,
            )
            for conflict in bundle.contradictions[:25]
        ],
        uncertainty_reason=bundle.uncertainty_reason,
        follow_up_questions=outcome.follow_up_questions[:5],
        trace=outcome.trace.as_dict() if settings.DEBUG else None,
    )


@router.post(
    "",
    response_model=ChatAnswerResponse,
    response_model_exclude_none=True,
    status_code=status.HTTP_200_OK,
    summary="Ask a grounded question against the NovaCart knowledge base",
    responses={
        401: {"description": "Missing or invalid bearer token."},
        422: {"description": "Malformed request payload or filters."},
        503: {"description": "Retrieval or reasoning backend unavailable."},
        504: {"description": "The reasoning pipeline exceeded its time budget."},
    },
)
async def chat(
    http_request: Request,
    current_user: CurrentUser,
    payload: Annotated[ChatRequest, Body(...)],
    engine: Annotated[ReasoningEngine, Depends(get_reasoning_engine)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChatAnswerResponse:
    """Run the planning, retrieval, evidence and generation pipeline.

    The endpoint never fabricates an answer: when the evidence is insufficient
    it returns an explicit statement of uncertainty with
    ``confidence="insufficient_evidence"`` and an empty citation list.
    """
    started = time.perf_counter()
    session_id = payload.session_id or new_session_id()
    request_id = getattr(http_request.state, "request_id", None) or http_request.headers.get(
        "X-Request-ID"
    )

    logger.info(
        "chat request received",
        extra={
            "user": current_user.username,
            "session_id": session_id,
            "query_length": len(payload.query),
            "top_k": payload.top_k,
            "filtered": payload.filters is not None,
        },
    )

    filters = _build_filters(payload)
    history = [f"{message.role}: {message.content}" for message in (payload.history or [])]

    try:
        outcome = await engine.areason(
            payload.query,
            history=history,
            top_k=payload.top_k,
            filters=filters,
        )
    except ReasoningError as exc:
        logger.warning("chat request rejected", extra={"error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    except RetrievalError as exc:
        logger.error("retrieval backend unavailable", extra={"error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The knowledge base is temporarily unavailable. Please retry shortly.",
        ) from exc
    except TimeoutError as exc:
        logger.error("reasoning timed out", extra={"session_id": session_id})
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="The request took too long to process. Try a narrower question.",
        ) from exc
    except Exception as exc:  # noqa: BLE001 - boundary handler
        logger.exception(
            "unhandled reasoning failure",
            extra={"session_id": session_id, "error_type": type(exc).__name__},
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The reasoning engine could not complete this request.",
        ) from exc

    elapsed = time.perf_counter() - started
    response = _to_response(
        request=payload,
        outcome=outcome,
        engine=engine,
        session_id=session_id,
        request_id=request_id,
        elapsed=elapsed,
        settings=settings,
    )

    logger.info(
        "chat request completed",
        extra={
            "user": current_user.username,
            "session_id": session_id,
            "confidence": str(response.confidence),
            "citations": len(response.citations),
            "sources_used": len(response.sources_used),
            "grounded": response.grounded,
            "processing_time": response.processing_time,
        },
    )
    return response


@router.post(
    "/session",
    status_code=status.HTTP_201_CREATED,
    summary="Allocate a new conversation session identifier",
)
async def create_session(current_user: CurrentUser) -> dict[str, str]:
    """Issue an opaque session id for clients that keep conversation history."""
    session_id = new_session_id()
    logger.info(
        "session created", extra={"user": current_user.username, "session_id": session_id}
    )
    return {"session_id": session_id}


@router.get(
    "/capabilities",
    summary="Report retrieval configuration and available filter facets",
)
async def capabilities(
    current_user: CurrentUser,
    engine: Annotated[ReasoningEngine, Depends(get_reasoning_engine)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    """Expose corpus statistics and the distinct values usable as filters."""
    facets: dict[str, list[str]] = {}
    for key in ("department", "warehouse", "supplier", "document_type"):
        try:
            facets[key] = engine.toolkit.retriever.facets(key)[:100]
        except Exception as exc:
            logger.warning("facet lookup failed", extra={"key": key, "error": str(exc)})
            facets[key] = []

    try:
        corpus = engine.toolkit.corpus_stats()
    except Exception as exc:
        logger.warning("corpus stats unavailable", extra={"error": str(exc)})
        corpus = {"available": False}

    return {
        "model": settings.GEMINI_MODEL,
        "default_top_k": settings.RETRIEVER_TOP_K,
        "max_top_k": 50,
        "score_threshold": settings.RETRIEVER_SCORE_THRESHOLD,
        "confidence_levels": [str(level) for level in AnswerConfidence],
        "filters": facets,
        "corpus": corpus,
        "requested_by": current_user.username,
    }


__all__ = [
    "ChatAnswerResponse",
    "ContradictionNote",
    "SourceUsed",
    "router",
]