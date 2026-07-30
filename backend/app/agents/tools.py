"""LangChain tools exposed to the NovaCart reasoning agent.

Each tool wraps the retrieval layer and returns structured results that always
carry full source metadata, so the agent can cite everything it uses. Tools are
built with :func:`langchain_core.tools.StructuredTool` and typed Pydantic
argument schemas, making them directly bindable to Gemini for function calling.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from typing import Annotated, Any, Final

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.document_models import DocumentType
from app.retrieval.metadata_filter import FilterError, MetadataFilter
from app.retrieval.reranker import RerankStrategy
from app.retrieval.retriever import RetrievalError, RetrievalResult, Retriever, get_retriever
from app.retrieval.vectorstore import SearchHit

logger = get_logger(__name__)

MAX_TOOL_TOP_K: Final[int] = 25
DEFAULT_SNIPPET_CHARS: Final[int] = 700


class ToolError(RuntimeError):
    """Raised when a reasoning tool cannot complete its request."""


# ---------------------------------------------------------------------- #
# Argument schemas
# ---------------------------------------------------------------------- #
class SearchDocumentsArgs(BaseModel):
    """Arguments for the general semantic search tool."""

    query: Annotated[str, Field(min_length=2, max_length=1_000, description="Natural-language search query.")]
    top_k: Annotated[int, Field(default=5, ge=1, le=MAX_TOOL_TOP_K, description="Number of passages to return.")] = 5
    document_types: Annotated[
        list[str] | None,
        Field(default=None, max_length=9, description="Restrict to these document types, e.g. ['policy','faq']."),
    ] = None
    department: Annotated[list[str] | None, Field(default=None, max_length=10)] = None
    warehouse: Annotated[list[str] | None, Field(default=None, max_length=10)] = None
    supplier: Annotated[list[str] | None, Field(default=None, max_length=10)] = None
    date_from: Annotated[date | None, Field(default=None, description="Earliest document date (YYYY-MM-DD).")] = None
    date_to: Annotated[date | None, Field(default=None, description="Latest document date (YYYY-MM-DD).")] = None

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ScopedSearchArgs(BaseModel):
    """Arguments for the single-dimension scoped search tools."""

    query: Annotated[str, Field(min_length=2, max_length=1_000)]
    value: Annotated[str, Field(min_length=1, max_length=128, description="The department, warehouse or supplier name.")]
    top_k: Annotated[int, Field(default=5, ge=1, le=MAX_TOOL_TOP_K)] = 5

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DateRangeSearchArgs(BaseModel):
    """Arguments for the date-bounded search tool."""

    query: Annotated[str, Field(min_length=2, max_length=1_000)]
    date_from: date | None = None
    date_to: date | None = None
    date_field: Annotated[str, Field(default="created_at", max_length=64)] = "created_at"
    top_k: Annotated[int, Field(default=5, ge=1, le=MAX_TOOL_TOP_K)] = 5

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class LookupDocumentArgs(BaseModel):
    """Arguments for fetching every chunk of a known document."""

    document_id: Annotated[str, Field(min_length=1, max_length=128)]
    limit: Annotated[int, Field(default=10, ge=1, le=50)] = 10

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class FacetArgs(BaseModel):
    """Arguments for enumerating distinct values of a metadata key."""

    key: Annotated[str, Field(min_length=2, max_length=64, description="Metadata key, e.g. 'department'.")]

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ---------------------------------------------------------------------- #
# Serialisation helpers
# ---------------------------------------------------------------------- #
def hit_to_payload(hit: SearchHit, *, snippet_chars: int = DEFAULT_SNIPPET_CHARS) -> dict[str, Any]:
    """Flatten a search hit into a compact, citation-ready JSON payload."""
    return {
        "chunk_id": hit.chunk_id,
        "document_id": hit.document_id,
        "title": hit.title,
        "content": hit.snippet(snippet_chars),
        "score": round(hit.score, 4),
        "rank": hit.rank,
        "source": hit.source(),
    }


def result_to_payload(
    result: RetrievalResult, *, snippet_chars: int = DEFAULT_SNIPPET_CHARS
) -> dict[str, Any]:
    """Serialise a retrieval result for return to the LLM."""
    return {
        "query": result.query,
        "returned": len(result.hits),
        "candidates_examined": result.candidates_examined,
        "filters": result.filters,
        "top_score": result.top_score,
        "results": [hit_to_payload(hit, snippet_chars=snippet_chars) for hit in result.hits],
        "note": (
            "No matching documents were found; do not fabricate an answer."
            if result.is_empty
            else "Cite every passage you use by its chunk_id."
        ),
    }


def _coerce_document_types(values: Sequence[str] | None) -> list[str] | None:
    if not values:
        return None
    coerced: list[str] = []
    for value in values:
        try:
            coerced.append(str(DocumentType(str(value).strip().lower())))
        except ValueError:
            logger.debug("ignoring unknown document type", extra={"value": str(value)})
    return coerced or None


def _build_filter(**kwargs: Any) -> MetadataFilter | None:
    """Construct a metadata filter, returning ``None`` when unconstrained."""
    try:
        metadata_filter = MetadataFilter(**{k: v for k, v in kwargs.items() if v is not None})
    except FilterError as exc:
        raise ToolError(f"Invalid filter: {exc}") from exc
    return None if metadata_filter.is_empty() else metadata_filter


# ---------------------------------------------------------------------- #
# Tool implementations
# ---------------------------------------------------------------------- #
class RetrievalToolkit:
    """Bundle of retrieval tools bound to a single retriever instance."""

    def __init__(
        self,
        *,
        retriever: Retriever | None = None,
        strategy: RerankStrategy = RerankStrategy.HEURISTIC,
        snippet_chars: int = DEFAULT_SNIPPET_CHARS,
    ) -> None:
        self.retriever = retriever or get_retriever()
        self.strategy = strategy
        self.snippet_chars = snippet_chars

    # -- raw callables --------------------------------------------------- #
    def search_documents(
        self,
        query: str,
        top_k: int = 5,
        document_types: list[str] | None = None,
        department: list[str] | None = None,
        warehouse: list[str] | None = None,
        supplier: list[str] | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
    ) -> dict[str, Any]:
        """Semantic search across the whole corpus with optional metadata filters."""
        metadata_filter = _build_filter(
            document_types=_coerce_document_types(document_types),
            department=department,
            warehouse=warehouse,
            supplier=supplier,
            date_from=date_from,
            date_to=date_to,
        )
        return self._run(query, top_k=top_k, filters=metadata_filter)

    def search_by_document_type(
        self, query: str, value: str, top_k: int = 5
    ) -> dict[str, Any]:
        """Search only within a single document type such as ``policy`` or ``manual``."""
        types = _coerce_document_types([value])
        if types is None:
            raise ToolError(
                f"Unknown document type '{value}'. Valid values: "
                f"{', '.join(str(t) for t in DocumentType)}."
            )
        return self._run(query, top_k=top_k, filters=_build_filter(document_types=types))

    def search_by_department(self, query: str, value: str, top_k: int = 5) -> dict[str, Any]:
        """Search restricted to one department."""
        return self._run(query, top_k=top_k, filters=_build_filter(department=[value]))

    def search_by_warehouse(self, query: str, value: str, top_k: int = 5) -> dict[str, Any]:
        """Search restricted to one warehouse."""
        return self._run(query, top_k=top_k, filters=_build_filter(warehouse=[value]))

    def search_by_supplier(self, query: str, value: str, top_k: int = 5) -> dict[str, Any]:
        """Search restricted to one supplier."""
        return self._run(query, top_k=top_k, filters=_build_filter(supplier=[value]))

    def search_by_date_range(
        self,
        query: str,
        date_from: date | None = None,
        date_to: date | None = None,
        date_field: str = "created_at",
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Search restricted to documents dated within a range."""
        if date_from is None and date_to is None:
            raise ToolError("At least one of date_from or date_to must be provided.")
        return self._run(
            query,
            top_k=top_k,
            filters=_build_filter(date_from=date_from, date_to=date_to, date_field=date_field),
        )

    def lookup_document(self, document_id: str, limit: int = 10) -> dict[str, Any]:
        """Fetch the stored chunks of a specific document by its identifier."""
        try:
            hits = self.retriever.vector_store.get_document_chunks(document_id, limit=limit)
        except Exception as exc:
            raise ToolError(f"Document lookup failed: {exc}") from exc

        return {
            "document_id": document_id,
            "returned": len(hits),
            "results": [hit_to_payload(hit, snippet_chars=self.snippet_chars) for hit in hits],
            "note": (
                "No document exists with that identifier."
                if not hits
                else "These are verbatim stored chunks."
            ),
        }

    def list_facets(self, key: str) -> dict[str, Any]:
        """List the distinct indexed values for a metadata key, to ground filters."""
        try:
            values = self.retriever.facets(key)
        except Exception as exc:
            raise ToolError(f"Facet lookup failed: {exc}") from exc
        return {"key": key, "count": len(values), "values": values[:200]}

    def corpus_stats(self) -> dict[str, Any]:
        """Report collection size and retrieval configuration."""
        try:
            return self.retriever.stats()
        except Exception as exc:
            raise ToolError(f"Stats lookup failed: {exc}") from exc

    # -- internals -------------------------------------------------------- #
    def _run(
        self, query: str, *, top_k: int, filters: MetadataFilter | None
    ) -> dict[str, Any]:
        settings = get_settings()
        resolved_k = min(MAX_TOOL_TOP_K, max(1, top_k or settings.RETRIEVER_TOP_K))
        try:
            result = self.retriever.retrieve(
                query, top_k=resolved_k, filters=filters, strategy=self.strategy
            )
        except RetrievalError as exc:
            raise ToolError(str(exc)) from exc
        return result_to_payload(result, snippet_chars=self.snippet_chars)

    # -- LangChain tool objects ------------------------------------------ #
    def as_tools(self) -> list[StructuredTool]:
        """Return the toolkit as LangChain :class:`StructuredTool` instances."""
        return [
            StructuredTool.from_function(
                func=self.search_documents,
                name="search_documents",
                description=(
                    "Search the NovaCart knowledge base for passages relevant to a question. "
                    "Optionally filter by document_types, department, warehouse, supplier and a "
                    "date range. Returns ranked passages, each with full source metadata. "
                    "Use this as the primary retrieval tool."
                ),
                args_schema=SearchDocumentsArgs,
                return_direct=False,
            ),
            StructuredTool.from_function(
                func=self.search_by_document_type,
                name="search_by_document_type",
                description=(
                    "Search within a single document type. Valid values: "
                    f"{', '.join(str(t) for t in DocumentType)}. "
                    "Use when the question clearly targets one kind of source, e.g. a policy."
                ),
                args_schema=ScopedSearchArgs,
            ),
            StructuredTool.from_function(
                func=self.search_by_department,
                name="search_by_department",
                description=(
                    "Search passages belonging to a single department. Call list_facets with "
                    "key='department' first if you are unsure of the exact name."
                ),
                args_schema=ScopedSearchArgs,
            ),
            StructuredTool.from_function(
                func=self.search_by_warehouse,
                name="search_by_warehouse",
                description=(
                    "Search passages belonging to a single warehouse, for stock, fulfilment or "
                    "location-specific questions."
                ),
                args_schema=ScopedSearchArgs,
            ),
            StructuredTool.from_function(
                func=self.search_by_supplier,
                name="search_by_supplier",
                description=(
                    "Search passages belonging to a single supplier, for sourcing, lead-time or "
                    "vendor-compliance questions."
                ),
                args_schema=ScopedSearchArgs,
            ),
            StructuredTool.from_function(
                func=self.search_by_date_range,
                name="search_by_date_range",
                description=(
                    "Search documents dated within a range. Use for temporal questions such as "
                    "'what changed last quarter'. At least one bound is required."
                ),
                args_schema=DateRangeSearchArgs,
            ),
            StructuredTool.from_function(
                func=self.lookup_document,
                name="lookup_document",
                description=(
                    "Retrieve the stored chunks of a specific document by its document_id. Use to "
                    "read more context around a passage you already found."
                ),
                args_schema=LookupDocumentArgs,
            ),
            StructuredTool.from_function(
                func=self.list_facets,
                name="list_facets",
                description=(
                    "List the distinct indexed values for a metadata key such as 'department', "
                    "'warehouse', 'supplier' or 'document_type'. Use to ground filter values "
                    "before searching."
                ),
                args_schema=FacetArgs,
            ),
        ]


def get_toolkit(
    *,
    retriever: Retriever | None = None,
    strategy: RerankStrategy = RerankStrategy.HEURISTIC,
) -> RetrievalToolkit:
    """Build a toolkit over the shared retriever."""
    return RetrievalToolkit(retriever=retriever, strategy=strategy)


def get_tools(
    *,
    retriever: Retriever | None = None,
    strategy: RerankStrategy = RerankStrategy.HEURISTIC,
) -> list[StructuredTool]:
    """Return the LangChain tool list for binding to Gemini."""
    return get_toolkit(retriever=retriever, strategy=strategy).as_tools()


def tools_by_name(tools: Sequence[StructuredTool] | None = None) -> dict[str, StructuredTool]:
    """Index tools by name for dispatching model-issued tool calls."""
    return {tool.name: tool for tool in (tools if tools is not None else get_tools())}


def execute_tool_call(
    call: dict[str, Any], registry: dict[str, StructuredTool] | None = None
) -> str:
    """Execute a single Gemini tool call and return a JSON string result.

    Errors are returned to the model as structured JSON rather than raised, so a
    bad tool call degrades into a retry instead of aborting the whole turn.
    """
    available = registry if registry is not None else tools_by_name()
    name = str(call.get("name", ""))
    args = call.get("args") or {}

    tool = available.get(name)
    if tool is None:
        return json.dumps({"error": f"Unknown tool '{name}'.", "available": sorted(available)})

    try:
        output = tool.invoke(args)
    except Exception as exc:
        logger.warning(
            "tool execution failed", extra={"tool": name, "error": str(exc), "error_type": type(exc).__name__}
        )
        return json.dumps({"error": str(exc), "tool": name})

    return json.dumps(output, default=str)


def collect_hits(
    toolkit: RetrievalToolkit,
    queries: Sequence[str],
    *,
    top_k: int = 5,
    filters: MetadataFilter | None = None,
) -> list[tuple[str, list[SearchHit]]]:
    """Run a batch of sub-queries and return raw hits paired with their query.

    This bypasses JSON serialisation so the evidence layer can work with full
    :class:`SearchHit` objects during deterministic (non-agentic) execution.
    """
    collected: list[tuple[str, list[SearchHit]]] = []
    for query in queries:
        try:
            result = toolkit.retriever.retrieve(
                query,
                top_k=min(MAX_TOOL_TOP_K, max(1, top_k)),
                filters=filters,
                strategy=toolkit.strategy,
            )
        except RetrievalError as exc:
            logger.warning("sub-query retrieval failed", extra={"query": query, "error": str(exc)})
            continue
        collected.append((query, result.hits))
    return collected


__all__ = [
    "DEFAULT_SNIPPET_CHARS",
    "MAX_TOOL_TOP_K",
    "DateRangeSearchArgs",
    "FacetArgs",
    "LookupDocumentArgs",
    "RetrievalToolkit",
    "ScopedSearchArgs",
    "SearchDocumentsArgs",
    "ToolError",
    "collect_hits",
    "execute_tool_call",
    "get_tools",
    "get_toolkit",
    "hit_to_payload",
    "result_to_payload",
    "tools_by_name",
]