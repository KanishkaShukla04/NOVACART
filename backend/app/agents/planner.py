"""Query planning for the NovaCart reasoning engine.

Analyses the user's question, classifies intent, decides which document types
must be consulted, extracts metadata constraints and produces a set of
retrieval sub-queries. Uses Gemini via LangChain with a deterministic
rule-based fallback so planning never becomes a hard dependency on the LLM.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from datetime import date
from enum import StrEnum
from functools import lru_cache
from typing import Annotated, Any, Final, Self

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.models.document_models import DocumentType
from app.retrieval.metadata_filter import MetadataFilter, parse_date

logger = get_logger(__name__)

MAX_SUB_QUERIES: Final[int] = 5
_YEAR_RE: Final[re.Pattern[str]] = re.compile(r"\b(20\d{2})\b")
_DATE_RE: Final[re.Pattern[str]] = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_QUOTED_RE: Final[re.Pattern[str]] = re.compile(r"[\"']([^\"']{2,64})[\"']")
_SKU_RE: Final[re.Pattern[str]] = re.compile(r"\b([A-Z]{2,5}-[A-Z0-9]{2,8}(?:-[A-Z0-9]{1,6})*)\b")


class QueryIntent(StrEnum):
    """Coarse classification of what the user is asking for."""

    FACTUAL_LOOKUP = "factual_lookup"
    COMPARISON = "comparison"
    AGGREGATION = "aggregation"
    TROUBLESHOOTING = "troubleshooting"
    POLICY = "policy"
    RECOMMENDATION = "recommendation"
    TEMPORAL = "temporal"
    UNSUPPORTED = "unsupported"


class QueryComplexity(StrEnum):
    """How much retrieval effort a question warrants."""

    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


INTENT_DOCUMENT_TYPES: Final[dict[QueryIntent, tuple[DocumentType, ...]]] = {
    QueryIntent.FACTUAL_LOOKUP: (DocumentType.PRODUCT, DocumentType.CATALOG, DocumentType.FAQ),
    QueryIntent.COMPARISON: (DocumentType.PRODUCT, DocumentType.CATALOG, DocumentType.REVIEW),
    QueryIntent.AGGREGATION: (DocumentType.ORDER, DocumentType.CATALOG, DocumentType.PRODUCT),
    QueryIntent.TROUBLESHOOTING: (DocumentType.MANUAL, DocumentType.FAQ, DocumentType.SUPPORT_TICKET),
    QueryIntent.POLICY: (DocumentType.POLICY, DocumentType.FAQ),
    QueryIntent.RECOMMENDATION: (DocumentType.PRODUCT, DocumentType.REVIEW, DocumentType.CATALOG),
    QueryIntent.TEMPORAL: (DocumentType.ORDER, DocumentType.CATALOG, DocumentType.POLICY),
    QueryIntent.UNSUPPORTED: (),
}

INTENT_KEYWORDS: Final[dict[QueryIntent, tuple[str, ...]]] = {
    QueryIntent.COMPARISON: ("compare", "versus", " vs ", "difference between", "better than", "which is better"),
    QueryIntent.AGGREGATION: ("how many", "total", "average", "count", "sum", "top ", "most ", "least ", "trend"),
    QueryIntent.TROUBLESHOOTING: ("not working", "error", "broken", "fix", "troubleshoot", "issue", "fault", "defect"),
    QueryIntent.POLICY: ("policy", "return", "refund", "warranty", "terms", "compliance", "sla", "eligib"),
    QueryIntent.RECOMMENDATION: ("recommend", "suggest", "best ", "should i", "which should", "ideal for"),
    QueryIntent.TEMPORAL: ("last month", "this quarter", "since", "between", "trend", "over time", "year"),
}

COMPLEXITY_TOP_K: Final[dict[QueryComplexity, int]] = {
    QueryComplexity.SIMPLE: 5,
    QueryComplexity.MODERATE: 8,
    QueryComplexity.COMPLEX: 12,
}

PLANNER_SYSTEM_PROMPT: Final[str] = """\
You are the query planner for NovaCart Intelligence, an enterprise retail knowledge system.
Analyse the user's question and produce a retrieval plan.

Return ONLY a JSON object with these keys:
  "intent": one of {intents}
  "complexity": one of ["simple", "moderate", "complex"]
  "document_types": array of {document_types}
  "sub_queries": 1-5 short, self-contained retrieval queries that together cover the question
  "key_entities": array of product names, SKUs, brands or concepts mentioned
  "department": array of department names mentioned, or []
  "warehouse": array of warehouse identifiers mentioned, or []
  "supplier": array of supplier names mentioned, or []
  "date_from": ISO date (YYYY-MM-DD) if the question implies a start date, else null
  "date_to": ISO date (YYYY-MM-DD) if the question implies an end date, else null
  "requires_retrieval": boolean — false only for greetings or meta questions
  "reasoning": one sentence explaining the plan

Rules:
- Sub-queries must be answerable from documents; never invent facts.
- Prefer fewer, higher-quality sub-queries.
- Set "intent" to "unsupported" if the question is out of scope for a retail knowledge base.
"""


class RetrievalStep(BaseModel):
    """A single retrieval action within the plan."""

    query: Annotated[str, Field(min_length=2, max_length=1_000)]
    document_types: Annotated[list[DocumentType], Field(default_factory=list, max_length=9)] 
    top_k: Annotated[int, Field(default=5, ge=1, le=50)] = 5
    rationale: Annotated[str | None, Field(default=None, max_length=500)] = None

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class QueryPlan(BaseModel):
    """Structured retrieval plan produced by the planner."""

    original_query: Annotated[str, Field(min_length=1, max_length=4_000)]
    intent: QueryIntent = QueryIntent.FACTUAL_LOOKUP
    complexity: QueryComplexity = QueryComplexity.SIMPLE
    document_types: Annotated[list[DocumentType], Field(default_factory=list, max_length=9)] 
    steps: Annotated[list[RetrievalStep], Field(default_factory=list, max_length=MAX_SUB_QUERIES)] 
    key_entities: Annotated[list[str], Field(default_factory=list, max_length=20)] 
    filters: MetadataFilter | None = None
    requires_retrieval: bool = True
    total_top_k: Annotated[int, Field(default=5, ge=1, le=100)] = 5
    reasoning: Annotated[str | None, Field(default=None, max_length=1_000)] = None
    planner_source: Annotated[str, Field(max_length=32)] = "heuristic"
    duration_ms: float = 0.0

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)

    @field_validator("key_entities", mode="after")
    @classmethod
    def _dedupe_entities(cls, value: list[str]) -> list[str]:
        seen: dict[str, None] = {}
        for entity in value:
            cleaned = entity.strip()
            if cleaned and len(cleaned) <= 128:
                seen.setdefault(cleaned, None)
        return list(seen)

    @model_validator(mode="after")
    def _ensure_at_least_one_step(self) -> Self:
        if self.requires_retrieval and not self.steps:
            object.__setattr__(
                self,
                "steps",
                [
                    RetrievalStep(
                        query=self.original_query,
                        document_types=self.document_types,
                        top_k=self.total_top_k,
                        rationale="Fallback: retrieve directly against the original question.",
                    )
                ],
            )
        return self

    @property
    def sub_queries(self) -> list[str]:
        return [step.query for step in self.steps]

    def describe(self) -> dict[str, Any]:
        return {
            "intent": str(self.intent),
            "complexity": str(self.complexity),
            "document_types": [str(t) for t in self.document_types],
            "sub_queries": self.sub_queries,
            "entities": self.key_entities,
            "filters": self.filters.describe() if self.filters else {},
            "requires_retrieval": self.requires_retrieval,
            "source": self.planner_source,
        }


# ---------------------------------------------------------------------- #
# Heuristic planning
# ---------------------------------------------------------------------- #
def classify_intent(query: str) -> QueryIntent:
    """Rule-based intent classification used as the LLM fallback."""
    lowered = f" {query.lower()} "
    scores: dict[QueryIntent, int] = {}
    for intent, keywords in INTENT_KEYWORDS.items():
        hits = sum(1 for keyword in keywords if keyword in lowered)
        if hits:
            scores[intent] = hits
    if not scores:
        return QueryIntent.FACTUAL_LOOKUP
    return max(scores.items(), key=lambda item: item[1])[0]


def assess_complexity(query: str, intent: QueryIntent) -> QueryComplexity:
    """Estimate how much retrieval breadth a question needs."""
    words = len(query.split())
    conjunctions = sum(query.lower().count(token) for token in (" and ", " or ", " also ", ";", "?"))

    if intent in {QueryIntent.COMPARISON, QueryIntent.AGGREGATION, QueryIntent.TEMPORAL}:
        return QueryComplexity.COMPLEX
    if words > 30 or conjunctions >= 2:
        return QueryComplexity.COMPLEX
    if words > 12 or conjunctions == 1:
        return QueryComplexity.MODERATE
    return QueryComplexity.SIMPLE


def extract_entities(query: str) -> list[str]:
    """Pull quoted phrases, SKU-like tokens and capitalised terms from the query."""
    entities: list[str] = []
    entities.extend(match.group(1).strip() for match in _QUOTED_RE.finditer(query))
    entities.extend(match.group(1) for match in _SKU_RE.finditer(query))
    entities.extend(
        token
        for token in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b", query)
        if token.lower() not in {"what", "which", "where", "when", "how", "does", "the"}
    )
    seen: dict[str, None] = {}
    for entity in entities:
        seen.setdefault(entity.strip(), None)
    return [entity for entity in seen if entity][:20]


def extract_date_range(query: str) -> tuple[date | None, date | None]:
    """Infer an explicit date range from ISO dates or bare years in the query."""
    explicit = [parse_date(match).date() for match in _DATE_RE.findall(query)]
    if len(explicit) >= 2:
        return min(explicit), max(explicit)
    if len(explicit) == 1:
        return explicit[0], None

    years = sorted({int(year) for year in _YEAR_RE.findall(query)})
    if not years:
        return None, None
    return date(years[0], 1, 1), date(years[-1], 12, 31)


def build_sub_queries(query: str, intent: QueryIntent, entities: Sequence[str]) -> list[str]:
    """Decompose a question into focused retrieval queries."""
    cleaned = query.strip()
    sub_queries: list[str] = [cleaned]

    if intent is QueryIntent.COMPARISON and len(entities) >= 2:
        sub_queries.extend(f"{entity} specifications features details" for entity in entities[:3])
    elif intent is QueryIntent.TROUBLESHOOTING:
        sub_queries.extend(
            [f"{cleaned} troubleshooting steps", f"{cleaned} known issues and resolutions"]
        )
    elif intent is QueryIntent.POLICY:
        sub_queries.append(f"{cleaned} policy terms and conditions")
    elif intent is QueryIntent.RECOMMENDATION:
        sub_queries.extend([f"{cleaned} customer reviews", f"{cleaned} product specifications"])

    seen: dict[str, None] = {}
    for item in sub_queries:
        trimmed = item.strip()
        if trimmed:
            seen.setdefault(trimmed, None)
    return list(seen)[:MAX_SUB_QUERIES]


def heuristic_plan(
    query: str,
    *,
    top_k: int | None = None,
    filters: MetadataFilter | None = None,
    settings: Settings | None = None,
) -> QueryPlan:
    """Build a retrieval plan without invoking the LLM."""
    cfg = settings or get_settings()
    cleaned = query.strip()
    intent = classify_intent(cleaned)
    complexity = assess_complexity(cleaned, intent)
    entities = extract_entities(cleaned)
    document_types = list(INTENT_DOCUMENT_TYPES.get(intent, ()))
    resolved_k = top_k or COMPLEXITY_TOP_K.get(complexity, cfg.RETRIEVER_TOP_K)

    date_from, date_to = extract_date_range(cleaned)
    resolved_filters = filters
    if (date_from or date_to) and resolved_filters is None:
        resolved_filters = MetadataFilter(date_from=date_from, date_to=date_to)
    elif (date_from or date_to) and resolved_filters is not None:
        resolved_filters = resolved_filters.model_copy(
            update={
                "date_from": resolved_filters.date_from or date_from,
                "date_to": resolved_filters.date_to or date_to,
            }
        )

    steps = [
        RetrievalStep(
            query=sub_query,
            document_types=document_types,
            top_k=resolved_k if index == 0 else max(3, resolved_k // 2),
            rationale=f"Heuristic decomposition for intent '{intent}'.",
        )
        for index, sub_query in enumerate(build_sub_queries(cleaned, intent, entities))
    ]

    return QueryPlan(
        original_query=cleaned,
        intent=intent,
        complexity=complexity,
        document_types=document_types,
        steps=steps,
        key_entities=entities,
        filters=resolved_filters,
        requires_retrieval=intent is not QueryIntent.UNSUPPORTED,
        total_top_k=resolved_k,
        reasoning=f"Rule-based plan: intent={intent}, complexity={complexity}.",
        planner_source="heuristic",
    )


# ---------------------------------------------------------------------- #
# LLM planning
# ---------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def get_planner_llm() -> ChatGoogleGenerativeAI:
    """Return a low-temperature Gemini client dedicated to planning."""
    cfg = get_settings()
    return ChatGoogleGenerativeAI(
        model=cfg.GEMINI_MODEL,
        google_api_key=cfg.GOOGLE_API_KEY.get_secret_value(),
        temperature=0.0,
        max_output_tokens=1_024,
        timeout=cfg.GEMINI_TIMEOUT_SECONDS,
        max_retries=cfg.GEMINI_MAX_RETRIES,
        convert_system_message_to_human=False,
    )


def _build_planner_chain() -> Any:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", PLANNER_SYSTEM_PROMPT),
            ("human", "Question: {question}\n\nConversation context:\n{context}"),
        ]
    ).partial(
        intents=json.dumps([str(intent) for intent in QueryIntent]),
        document_types=json.dumps([str(doc_type) for doc_type in DocumentType]),
    )
    return prompt | get_planner_llm() | JsonOutputParser()


def _coerce_document_types(values: Any) -> list[DocumentType]:
    result: list[DocumentType] = []
    for value in values or []:
        try:
            result.append(DocumentType(str(value).strip().lower()))
        except ValueError:
            continue
    return result


def _plan_from_payload(
    payload: dict[str, Any],
    *,
    query: str,
    top_k: int | None,
    filters: MetadataFilter | None,
    settings: Settings,
) -> QueryPlan:
    try:
        intent = QueryIntent(str(payload.get("intent", "")).strip().lower())
    except ValueError:
        intent = classify_intent(query)
    try:
        complexity = QueryComplexity(str(payload.get("complexity", "")).strip().lower())
    except ValueError:
        complexity = assess_complexity(query, intent)

    document_types = _coerce_document_types(payload.get("document_types")) or list(
        INTENT_DOCUMENT_TYPES.get(intent, ())
    )
    resolved_k = top_k or COMPLEXITY_TOP_K.get(complexity, settings.RETRIEVER_TOP_K)

    raw_sub_queries = [
        str(item).strip()
        for item in (payload.get("sub_queries") or [])
        if str(item).strip()
    ][:MAX_SUB_QUERIES] or [query]

    merged_filters = filters
    filter_update: dict[str, Any] = {}
    for key, target in (
        ("department", "department"),
        ("warehouse", "warehouse"),
        ("supplier", "supplier"),
    ):
        values = [str(v).strip() for v in (payload.get(key) or []) if str(v).strip()]
        if values:
            filter_update[target] = values
    for key in ("date_from", "date_to"):
        raw = payload.get(key)
        if raw:
            try:
                filter_update[key] = parse_date(str(raw)).date()
            except Exception:
                continue
    if filter_update:
        merged_filters = (
            merged_filters.model_copy(update=filter_update)
            if merged_filters is not None
            else MetadataFilter(**filter_update)
        )

    steps = [
        RetrievalStep(
            query=sub_query,
            document_types=document_types,
            top_k=resolved_k if index == 0 else max(3, resolved_k // 2),
            rationale=str(payload.get("reasoning") or "")[:500] or None,
        )
        for index, sub_query in enumerate(raw_sub_queries)
    ]

    return QueryPlan(
        original_query=query,
        intent=intent,
        complexity=complexity,
        document_types=document_types,
        steps=steps,
        key_entities=[str(e).strip() for e in (payload.get("key_entities") or []) if str(e).strip()],
        filters=merged_filters,
        requires_retrieval=bool(payload.get("requires_retrieval", True))
        and intent is not QueryIntent.UNSUPPORTED,
        total_top_k=resolved_k,
        reasoning=str(payload.get("reasoning") or "")[:1_000] or None,
        planner_source="gemini",
    )


def plan_query(
    query: str,
    *,
    history: Sequence[str] | None = None,
    top_k: int | None = None,
    filters: MetadataFilter | None = None,
    use_llm: bool = True,
    settings: Settings | None = None,
) -> QueryPlan:
    """Produce a retrieval plan, preferring Gemini and falling back to heuristics."""
    if not query or not query.strip():
        raise ValueError("query must not be empty")

    cfg = settings or get_settings()
    cleaned = query.strip()
    started = time.perf_counter()

    if use_llm:
        try:
            payload = _build_planner_chain().invoke(
                {
                    "question": cleaned,
                    "context": "\n".join(history or []) or "(none)",
                }
            )
            if isinstance(payload, dict):
                plan = _plan_from_payload(
                    payload, query=cleaned, top_k=top_k, filters=filters, settings=cfg
                )
                plan.duration_ms = round((time.perf_counter() - started) * 1000, 2)
                logger.info("planned query with Gemini", extra=plan.describe())
                return plan
            logger.warning("planner returned a non-object payload; using heuristics")
        except Exception as exc:
            logger.warning(
                "LLM planning failed; falling back to heuristics",
                extra={"error": str(exc), "error_type": type(exc).__name__},
            )

    plan = heuristic_plan(cleaned, top_k=top_k, filters=filters, settings=cfg)
    plan.duration_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info("planned query heuristically", extra=plan.describe())
    return plan


__all__ = [
    "COMPLEXITY_TOP_K",
    "INTENT_DOCUMENT_TYPES",
    "MAX_SUB_QUERIES",
    "QueryComplexity",
    "QueryIntent",
    "QueryPlan",
    "RetrievalStep",
    "assess_complexity",
    "build_sub_queries",
    "classify_intent",
    "extract_date_range",
    "extract_entities",
    "get_planner_llm",
    "heuristic_plan",
    "plan_query",
]