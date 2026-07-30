"""Format-specific parsers converting :class:`RawDocument` bytes into clean text.

Each parser returns one or more :class:`ParsedDocument` objects. Structured
formats (JSON, CSV) fan out to one parsed document per record so that row-level
metadata such as SKU, brand and price survives into the vector index.
"""

from __future__ import annotations

import csv
import io
import json
import re
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Final

from app.core.logging import get_logger
from app.ingestion.loader import FileFormat, RawDocument

logger = get_logger(__name__)

_CONTROL_CHARS_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_EXCESS_NEWLINES_RE: Final[re.Pattern[str]] = re.compile(r"\n{3,}")
_TRAILING_SPACE_RE: Final[re.Pattern[str]] = re.compile(r"[ \t]+$", re.MULTILINE)
_HYPHEN_BREAK_RE: Final[re.Pattern[str]] = re.compile(r"(\w)-\n(\w)")
_MD_IMAGE_RE: Final[re.Pattern[str]] = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE: Final[re.Pattern[str]] = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_CODE_FENCE_RE: Final[re.Pattern[str]] = re.compile(r"^```.*$", re.MULTILINE)
_MD_HEADING_RE: Final[re.Pattern[str]] = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
_HTML_TAG_RE: Final[re.Pattern[str]] = re.compile(r"<[^>]{1,200}>")

_TEXT_KEYS: Final[tuple[str, ...]] = (
    "content", "text", "body", "description", "summary", "answer", "review", "details",
)
_TITLE_KEYS: Final[tuple[str, ...]] = ("title", "name", "product_name", "heading", "question")
_ID_KEYS: Final[tuple[str, ...]] = ("id", "document_id", "sku", "product_id", "uid", "key")


class ParserError(RuntimeError):
    """Raised when a document cannot be parsed into usable text."""


@dataclass(slots=True)
class ParsedDocument:
    """Clean text extracted from a source document or one of its records."""

    document_id: str
    title: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.content.strip():
            raise ParserError(f"Parsed document '{self.document_id}' contains no text")


# ---------------------------------------------------------------------- #
# Text normalization
# ---------------------------------------------------------------------- #
def normalize_text(text: str) -> str:
    """Normalize unicode, strip control characters and collapse blank runs."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace(" ", " ").replace("﻿", "")
    normalized = _CONTROL_CHARS_RE.sub("", normalized)
    normalized = _HYPHEN_BREAK_RE.sub(r"\1\2", normalized)
    normalized = _TRAILING_SPACE_RE.sub("", normalized)
    normalized = _EXCESS_NEWLINES_RE.sub("\n\n", normalized)
    return normalized.strip()


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float, str)):
        return str(value)
    if isinstance(value, (list, tuple, set)):
        return ", ".join(_stringify(item) for item in value if item is not None)
    if isinstance(value, dict):
        return "; ".join(f"{k}: {_stringify(v)}" for k, v in value.items() if v is not None)
    return str(value)


def _first_present(record: dict[str, Any], keys: Iterable[str]) -> Any:
    lowered = {str(k).lower(): v for k, v in record.items()}
    for key in keys:
        value = lowered.get(key)
        if value not in (None, "", [], {}):
            return value
    return None


def _scalar_metadata(record: dict[str, Any], *, limit: int = 40) -> dict[str, Any]:
    """Keep JSON-scalar fields so they can be persisted as vector metadata."""
    result: dict[str, Any] = {}
    for key, value in record.items():
        if len(result) >= limit:
            break
        safe_key = re.sub(r"[^a-z0-9_]", "_", str(key).strip().lower())[:64]
        if not safe_key or safe_key in _TEXT_KEYS:
            continue
        if isinstance(value, (str, int, float, bool)):
            if isinstance(value, str):
                trimmed = value.strip()
                if not trimmed or len(trimmed) > 512:
                    continue
                result[safe_key] = trimmed
            else:
                result[safe_key] = value
    return result


def _record_to_text(record: dict[str, Any]) -> str:
    """Render a flat record as ``Field: value`` lines for embedding."""
    lines: list[str] = []
    for key, value in record.items():
        rendered = _stringify(value).strip()
        if not rendered:
            continue
        label = str(key).replace("_", " ").strip().title()
        lines.append(f"{label}: {rendered}")
    return "\n".join(lines)


# ---------------------------------------------------------------------- #
# Format parsers
# ---------------------------------------------------------------------- #
def parse_pdf(document: RawDocument) -> list[ParsedDocument]:
    """Extract text from a PDF, one parsed document per page."""
    try:
        import pypdf
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ParserError("pypdf is required to parse PDF files") from exc

    try:
        reader = pypdf.PdfReader(io.BytesIO(document.raw_bytes))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise ParserError(f"PDF is encrypted: {document.source_path.name}") from exc
    except ParserError:
        raise
    except Exception as exc:
        raise ParserError(f"Failed to open PDF {document.source_path.name}: {exc}") from exc

    info = reader.metadata or {}
    pdf_title = _stringify(info.get("/Title")).strip() or document.title
    author = _stringify(info.get("/Author")).strip() or None

    parsed: list[ParsedDocument] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = normalize_text(page.extract_text() or "")
        except Exception as exc:
            logger.warning(
                "failed to extract PDF page",
                extra={"file": document.source_path.name, "page": page_number, "error": str(exc)},
            )
            continue
        if len(text) < 10:
            continue
        parsed.append(
            ParsedDocument(
                document_id=f"{document.document_id}::p{page_number:04d}",
                title=f"{pdf_title} (page {page_number})",
                content=text,
                metadata={
                    **document.to_metadata(),
                    "page": page_number,
                    "page_count": len(reader.pages),
                    "pdf_title": pdf_title,
                    **({"author": author} if author else {}),
                },
            )
        )

    if not parsed:
        raise ParserError(
            f"No extractable text in {document.source_path.name}; the PDF may be a scan requiring OCR"
        )
    return parsed


def parse_txt(document: RawDocument) -> list[ParsedDocument]:
    """Parse a plain text document."""
    content = normalize_text(document.decode())
    if not content:
        raise ParserError(f"No text content in {document.source_path.name}")
    return [
        ParsedDocument(
            document_id=document.document_id,
            title=document.title,
            content=content,
            metadata=document.to_metadata(),
        )
    ]


def parse_markdown(document: RawDocument, *, strip_syntax: bool = True) -> list[ParsedDocument]:
    """Parse Markdown, optionally stripping syntax while retaining heading text."""
    text = document.decode()
    headings = [match.group(2).strip() for match in _MD_HEADING_RE.finditer(text)]

    if strip_syntax:
        text = _MD_IMAGE_RE.sub("", text)
        text = _MD_LINK_RE.sub(r"\1", text)
        text = _MD_CODE_FENCE_RE.sub("", text)
        text = _HTML_TAG_RE.sub("", text)
        text = _MD_HEADING_RE.sub(r"\2", text)
        text = re.sub(r"(\*\*|__|\*|_|`)", "", text)
        text = re.sub(r"^\s{0,3}>\s?", "", text, flags=re.MULTILINE)

    content = normalize_text(text)
    if not content:
        raise ParserError(f"No text content in {document.source_path.name}")

    metadata = document.to_metadata()
    if headings:
        metadata["headings"] = headings[:20]

    return [
        ParsedDocument(
            document_id=document.document_id,
            title=headings[0] if headings else document.title,
            content=content,
            metadata=metadata,
        )
    ]


def parse_json(document: RawDocument, *, max_records: int = 50_000) -> list[ParsedDocument]:
    """Parse JSON or JSON Lines; each object becomes its own parsed document."""
    text = document.decode().strip()
    if not text:
        raise ParserError(f"Empty JSON file: {document.source_path.name}")

    records: list[Any]
    if document.source_path.suffix.lower() in {".jsonl", ".ndjson"}:
        records = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                logger.warning(
                    "skipping malformed JSONL line",
                    extra={"file": document.source_path.name, "line": line_number, "error": str(exc)},
                )
    else:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ParserError(f"Invalid JSON in {document.source_path.name}: {exc}") from exc
        if isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict):
            nested = next(
                (v for v in payload.values() if isinstance(v, list) and v and isinstance(v[0], dict)),
                None,
            )
            records = nested if nested is not None else [payload]
        else:
            records = [payload]

    if not records:
        raise ParserError(f"No records found in {document.source_path.name}")

    base_metadata = document.to_metadata()
    parsed: list[ParsedDocument] = []

    for index, record in enumerate(records[:max_records]):
        if isinstance(record, dict):
            content_value = _first_present(record, _TEXT_KEYS)
            content = normalize_text(
                _stringify(content_value) if content_value else _record_to_text(record)
            )
            title = _stringify(_first_present(record, _TITLE_KEYS)).strip() or f"{document.title} #{index + 1}"
            record_id = _stringify(_first_present(record, _ID_KEYS)).strip()
            record_metadata = _scalar_metadata(record)
        else:
            content = normalize_text(_stringify(record))
            title = f"{document.title} #{index + 1}"
            record_id = ""
            record_metadata = {}

        if len(content) < 5:
            continue

        suffix = re.sub(r"[^A-Za-z0-9._-]", "-", record_id)[:48] if record_id else f"{index:05d}"
        parsed.append(
            ParsedDocument(
                document_id=f"{document.document_id}::{suffix}",
                title=title[:512],
                content=content,
                metadata={**base_metadata, **record_metadata, "record_index": index},
            )
        )

    if not parsed:
        raise ParserError(f"No usable text extracted from {document.source_path.name}")
    return parsed


def parse_csv(document: RawDocument, *, max_rows: int = 200_000) -> list[ParsedDocument]:
    """Parse CSV/TSV; each row becomes its own parsed document."""
    text = document.decode()
    if not text.strip():
        raise ParserError(f"Empty CSV file: {document.source_path.name}")

    sample = text[:8_192]
    delimiter = "\t" if document.source_path.suffix.lower() == ".tsv" else ","
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        logger.debug("delimiter sniffing failed; using default", extra={"delimiter": delimiter})

    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        raise ParserError(f"CSV has no header row: {document.source_path.name}")

    base_metadata = {**document.to_metadata(), "columns": list(reader.fieldnames)[:50]}
    parsed: list[ParsedDocument] = []

    for index, row in enumerate(reader):
        if index >= max_rows:
            logger.warning("CSV row limit reached", extra={"file": document.source_path.name, "limit": max_rows})
            break

        clean_row = {
            str(k).strip(): v
            for k, v in row.items()
            if k is not None and v not in (None, "")
        }
        if not clean_row:
            continue

        content_value = _first_present(clean_row, _TEXT_KEYS)
        content = normalize_text(
            _stringify(content_value) if content_value else _record_to_text(clean_row)
        )
        if len(content) < 5:
            continue

        title = _stringify(_first_present(clean_row, _TITLE_KEYS)).strip() or f"{document.title} row {index + 1}"
        row_id = _stringify(_first_present(clean_row, _ID_KEYS)).strip()
        suffix = re.sub(r"[^A-Za-z0-9._-]", "-", row_id)[:48] if row_id else f"r{index:06d}"

        parsed.append(
            ParsedDocument(
                document_id=f"{document.document_id}::{suffix}",
                title=title[:512],
                content=content,
                metadata={**base_metadata, **_scalar_metadata(clean_row), "row_index": index},
            )
        )

    if not parsed:
        raise ParserError(f"No usable rows in {document.source_path.name}")
    return parsed


PARSER_REGISTRY: Final[dict[FileFormat, Callable[[RawDocument], list[ParsedDocument]]]] = {
    FileFormat.PDF: parse_pdf,
    FileFormat.TXT: parse_txt,
    FileFormat.MARKDOWN: parse_markdown,
    FileFormat.JSON: parse_json,
    FileFormat.CSV: parse_csv,
}


def parse_document(document: RawDocument) -> list[ParsedDocument]:
    """Dispatch ``document`` to the parser registered for its format."""
    parser = PARSER_REGISTRY.get(document.file_format)
    if parser is None:
        raise ParserError(f"No parser registered for format '{document.file_format}'")

    parsed = parser(document)
    logger.info(
        "parsed document",
        extra={
            "file": document.source_path.name,
            "format": str(document.file_format),
            "records": len(parsed),
            "characters": sum(len(item.content) for item in parsed),
        },
    )
    return parsed


__all__ = [
    "PARSER_REGISTRY",
    "ParsedDocument",
    "ParserError",
    "normalize_text",
    "parse_csv",
    "parse_document",
    "parse_json",
    "parse_markdown",
    "parse_pdf",
    "parse_txt",
]