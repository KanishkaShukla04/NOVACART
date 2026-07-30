"""Metadata filtering for NovaCart Intelligence retrieval.

Translates the user-facing filter surface (``department``, ``warehouse``,
``supplier`` and date ranges, plus catalogue attributes) into a ChromaDB
``where`` clause, and provides a post-retrieval fallback filter for metadata
that cannot be expressed natively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from datetime import date, datetime, timezone
from typing import Annotated, Any, Final, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.logging import get_logger

logger = get_logger(__name__)

DATE_FIELDS: Final[tuple[str, ...]] = ("created_at", "updated_at", "modified_at", "event_date")
DEFAULT_DATE_FIELD: Final[str] = "created_at"

_DATE_FORMATS: Final[tuple[str, ...]] = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
)
_NORMALIZE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")


class FilterError(ValueError):
    """Raised when a filter specification is invalid or unusable."""


def normalize_value(value: str) -> str:
    """Lowercase, collapse whitespace and trim a categorical filter value."""
    return _NORMALIZE_RE.sub(" ", str(value).strip().lower())


def parse_date(value: str | date | datetime) -> datetime:
    """Parse a date-ish value into a timezone-aware UTC datetime."""
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)

    text = str(value).strip()
    if not text:
        raise FilterError("date value must not be empty")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise FilterError(f"Unrecognised date format: '{value}'")


def to_epoch(value: str | date | datetime) -> int:
    """Convert a date-ish value into a UTC epoch second, for numeric comparisons."""
    return int(parse_date(value).timestamp())


class MetadataFilter(BaseModel):
    """User-facing retrieval filter surface."""

    department: Annotated[list[str] | None, Field(default=None, max_length=25)] = None
    warehouse: Annotated[list[str] | None, Field(default=None, max_length=50)] = None
    supplier: Annotated[list[str] | None, Field(default=None, max_length=50)] = None

    date_from: date | datetime | None = None
    date_to: date | datetime | None = None
    date_field: Annotated[str, Field(max_length=64)] = DEFAULT_DATE_FIELD

    document_ids: Annotated[list[str] | None, Field(default=None, max_length=200)] = None
    document_types: Annotated[list[str] | None, Field(default=None, max_length=15)] = None
    categories: Annotated[list[str] | None, Field(default=None, max_length=30)] = None
    brands: Annotated[list[str] | None, Field(default=None, max_length=30)] = None
    skus: Annotated[list[str] | None, Field(default=None, max_length=100)] = None
    tags: Annotated[list[str] | None, Field(default=None, max_length=30)] = None
    language: Annotated[str | None, Field(default=None, min_length=2, max_length=5)] = None
    tenant_id: Annotated[str | None, Field(default=None, max_length=64)] = None

    min_price: Annotated[float | None, Field(default=None, ge=0, le=1_000_000)] = None
    max_price: Annotated[float | None, Field(default=None, ge=0, le=1_000_000)] = None
    min_rating: Annotated[float | None, Field(default=None, ge=0, le=5)] = None
    in_stock_only: bool = False

    contains_text: Annotated[str | None, Field(default=None, min_length=2, max_length=256)] = None

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        json_schema_extra={
            "examples": [
                {
                    "department": ["electronics"],
                    "warehouse": ["wh-mumbai-01"],
                    "supplier": ["aurora-labs"],
                    "date_from": "2026-01-01",
                    "date_to": "2026-06-30",
                }
            ]
        },
    )

    @field_validator(
        "department", "warehouse", "supplier", "categories", "brands", "tags", "document_types",
        mode="after",
    )
    @classmethod
    def _normalize_lists(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = {normalize_value(item) for item in value if str(item).strip()}
        return sorted(cleaned) or None

    @field_validator("skus", "document_ids", mode="after")
    @classmethod
    def _normalize_ids(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = {str(item).strip() for item in value if str(item).strip()}
        return sorted(cleaned) or None

    @field_validator("date_field", mode="after")
    @classmethod
    def _validate_date_field(cls, value: str) -> str:
        field_name = value.strip().lower()
        if field_name not in DATE_FIELDS:
            raise FilterError(
                f"date_field must be one of: {', '.join(DATE_FIELDS)}"
            )
        return field_name

    @model_validator(mode="after")
    def _validate_ranges(self) -> Self:
        if self.date_from and self.date_to and parse_date(self.date_from) > parse_date(self.date_to):
            raise FilterError("date_from must not be later than date_to")
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise FilterError("min_price must not exceed max_price")
        return self

    # -- introspection -------------------------------------------------- #
    def is_empty(self) -> bool:
        """Report whether the filter would narrow the search space at all."""
        return not any(
            [
                self.department, self.warehouse, self.supplier,
                self.date_from, self.date_to,
                self.document_ids, self.document_types, self.categories,
                self.brands, self.skus, self.tags,
                self.language, self.tenant_id,
                self.min_price is not None, self.max_price is not None,
                self.min_rating is not None, self.in_stock_only,
                self.contains_text,
            ]
        )

    def describe(self) -> dict[str, Any]:
        """Human-readable summary of the active constraints, for logging."""
        return {
            key: value
            for key, value in self.model_dump(mode="json", exclude_none=True).items()
            if value not in (False, [], "", DEFAULT_DATE_FIELD)
        }

    # -- translation ---------------------------------------------------- #
    def to_chroma_where(self) -> dict[str, Any] | None:
        """Build a ChromaDB ``where`` clause, or ``None`` when unconstrained."""
        clauses: list[dict[str, Any]] = []

        def add_in(field_name: str, values: Sequence[str] | None) -> None:
            if not values:
                return
            clauses.append(
                {field_name: values[0]} if len(values) == 1 else {field_name: {"$in": list(values)}}
            )

        add_in("department", self.department)
        add_in("warehouse", self.warehouse)
        add_in("supplier", self.supplier)
        add_in("document_id", self.document_ids)
        add_in("document_type", self.document_types)
        add_in("category", self.categories)
        add_in("brand", self.brands)
        add_in("sku", self.skus)

        if self.language:
            clauses.append({"language": self.language.lower()})
        if self.tenant_id:
            clauses.append({"tenant_id": self.tenant_id})
        if self.min_price is not None:
            clauses.append({"price": {"$gte": self.min_price}})
        if self.max_price is not None:
            clauses.append({"price": {"$lte": self.max_price}})
        if self.min_rating is not None:
            clauses.append({"rating": {"$gte": self.min_rating}})
        if self.in_stock_only:
            clauses.append({"in_stock": True})

        epoch_field = f"{self.date_field}_epoch"
        if self.date_from is not None:
            clauses.append({epoch_field: {"$gte": to_epoch(self.date_from)}})
        if self.date_to is not None:
            clauses.append({epoch_field: {"$lte": to_epoch(self.date_to)}})

        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    def to_chroma_where_document(self) -> dict[str, Any] | None:
        """Build a ChromaDB full-text ``where_document`` clause."""
        if not self.contains_text:
            return None
        return {"$contains": self.contains_text}

    # -- post-filtering fallback ---------------------------------------- #
    def matches(self, metadata: dict[str, Any]) -> bool:
        """Evaluate the filter in Python, for stores lacking native support.

        Dates fall back to string parsing when the ``*_epoch`` companion field
        is absent from the indexed metadata.
        """
        def categorical(key: str, allowed: Sequence[str] | None) -> bool:
            if not allowed:
                return True
            value = metadata.get(key)
            return value is not None and normalize_value(str(value)) in set(allowed)

        def exact(key: str, allowed: Sequence[str] | None) -> bool:
            if not allowed:
                return True
            value = metadata.get(key)
            return value is not None and str(value) in set(allowed)

        if not all(
            [
                categorical("department", self.department),
                categorical("warehouse", self.warehouse),
                categorical("supplier", self.supplier),
                categorical("category", self.categories),
                categorical("brand", self.brands),
                categorical("document_type", self.document_types),
                exact("sku", self.skus),
                exact("document_id", self.document_ids),
            ]
        ):
            return False

        if self.language and str(metadata.get("language", "")).lower() != self.language.lower():
            return False
        if self.tenant_id and str(metadata.get("tenant_id", "")) != self.tenant_id:
            return False
        if self.in_stock_only and metadata.get("in_stock") is not True:
            return False

        if self.tags:
            raw_tags = metadata.get("tags")
            present = (
                {normalize_value(t) for t in raw_tags.split(",")}
                if isinstance(raw_tags, str)
                else {normalize_value(str(t)) for t in (raw_tags or [])}
            )
            if not present & set(self.tags):
                return False

        for key, bound, comparator in (
            ("price", self.min_price, "gte"),
            ("price", self.max_price, "lte"),
            ("rating", self.min_rating, "gte"),
        ):
            if bound is None:
                continue
            value = metadata.get(key)
            if not isinstance(value, (int, float)):
                return False
            if comparator == "gte" and value < bound:
                return False
            if comparator == "lte" and value > bound:
                return False

        if self.date_from is not None or self.date_to is not None:
            raw = metadata.get(f"{self.date_field}_epoch") or metadata.get(self.date_field)
            if raw is None:
                return False
            try:
                stamp = int(raw) if isinstance(raw, (int, float)) else to_epoch(str(raw))
            except (FilterError, ValueError):
                return False
            if self.date_from is not None and stamp < to_epoch(self.date_from):
                return False
            if self.date_to is not None and stamp > to_epoch(self.date_to):
                return False

        if self.contains_text:
            haystack = " ".join(
                str(v) for v in metadata.values() if isinstance(v, (str, int, float))
            ).lower()
            if self.contains_text.lower() not in haystack:
                return False

        return True


def apply_filter(
    items: Iterable[Any], metadata_filter: MetadataFilter | None
) -> list[Any]:
    """Post-filter objects exposing a ``.metadata`` mapping."""
    if metadata_filter is None or metadata_filter.is_empty():
        return list(items)

    kept = [item for item in items if metadata_filter.matches(getattr(item, "metadata", {}) or {})]
    logger.debug(
        "applied post-retrieval filter",
        extra={"kept": len(kept), "filters": metadata_filter.describe()},
    )
    return kept


def build_where(
    *,
    department: str | Sequence[str] | None = None,
    warehouse: str | Sequence[str] | None = None,
    supplier: str | Sequence[str] | None = None,
    date_from: str | date | datetime | None = None,
    date_to: str | date | datetime | None = None,
    date_field: str = DEFAULT_DATE_FIELD,
    **extra: Any,
) -> dict[str, Any] | None:
    """Convenience helper building a ``where`` clause from loose keyword args."""

    def listify(value: str | Sequence[str] | None) -> list[str] | None:
        if value is None:
            return None
        return [value] if isinstance(value, str) else list(value)

    return MetadataFilter(
        department=listify(department),
        warehouse=listify(warehouse),
        supplier=listify(supplier),
        date_from=date_from,
        date_to=date_to,
        date_field=date_field,
        **extra,
    ).to_chroma_where()


def date_metadata(value: str | date | datetime, *, field_name: str = DEFAULT_DATE_FIELD) -> dict[str, Any]:
    """Produce the ISO + epoch metadata pair required for date range filtering.

    Index this alongside your documents so ``date_from``/``date_to`` filters can
    be pushed down into ChromaDB instead of being applied post-retrieval.
    """
    parsed = parse_date(value)
    return {
        field_name: parsed.isoformat(timespec="seconds"),
        f"{field_name}_epoch": int(parsed.timestamp()),
    }


__all__ = [
    "DATE_FIELDS",
    "DEFAULT_DATE_FIELD",
    "FilterError",
    "MetadataFilter",
    "apply_filter",
    "build_where",
    "date_metadata",
    "normalize_value",
    "parse_date",
    "to_epoch",
]