"""Chunking for NovaCart Intelligence.

Wraps LangChain's ``RecursiveCharacterTextSplitter`` with project defaults
(``chunk_size=800``, ``chunk_overlap=150``) and propagates all parent document
metadata onto every produced chunk.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from app.core.logging import get_logger
from app.ingestion.parser import ParsedDocument

logger = get_logger(__name__)

DEFAULT_CHUNK_SIZE: Final[int] = 800
DEFAULT_CHUNK_OVERLAP: Final[int] = 150
MIN_CHUNK_CHARS: Final[int] = 30

SEPARATORS: Final[list[str]] = [
    "\n\n\n",
    "\n\n",
    "\n",
    ". ",
    "! ",
    "? ",
    "; ",
    ", ",
    " ",
    "",
]

MARKDOWN_HEADERS: Final[list[tuple[str, str]]] = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]

_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"[ \t]{2,}")


class ChunkingError(RuntimeError):
    """Raised when a document cannot be split into usable chunks."""


@dataclass(slots=True)
class Chunk:
    """A single embeddable slice of a parsed document."""

    chunk_id: str
    document_id: str
    chunk_index: int
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        return len(self.content)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()

    def to_langchain(self) -> LCDocument:
        """Convert to a LangChain ``Document`` for downstream chains."""
        return LCDocument(
            page_content=self.content,
            metadata={
                **self.metadata,
                "chunk_id": self.chunk_id,
                "document_id": self.document_id,
                "chunk_index": self.chunk_index,
            },
        )


def build_splitter(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    *,
    separators: Sequence[str] | None = None,
    keep_separator: bool = True,
) -> RecursiveCharacterTextSplitter:
    """Construct a configured ``RecursiveCharacterTextSplitter``."""
    if chunk_size <= 0:
        raise ChunkingError("chunk_size must be positive")
    if chunk_overlap < 0:
        raise ChunkingError("chunk_overlap must not be negative")
    if chunk_overlap >= chunk_size:
        raise ChunkingError("chunk_overlap must be smaller than chunk_size")

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=list(separators) if separators else SEPARATORS,
        length_function=len,
        keep_separator=keep_separator,
        add_start_index=True,
        strip_whitespace=True,
        is_separator_regex=False,
    )


def build_chunk_id(document_id: str, chunk_index: int) -> str:
    """Deterministic, ChromaDB-safe chunk identifier."""
    safe = re.sub(r"[^A-Za-z0-9._:-]", "-", document_id)[:120]
    return f"{safe}::{chunk_index:04d}"


def _clean(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def chunk_text(
    text: str,
    *,
    document_id: str,
    metadata: dict[str, Any] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    splitter: RecursiveCharacterTextSplitter | None = None,
) -> list[Chunk]:
    """Split raw ``text`` into overlapping chunks with propagated metadata."""
    if not text or not text.strip():
        raise ChunkingError(f"Cannot chunk empty text for document '{document_id}'")

    active = splitter or build_splitter(chunk_size, chunk_overlap)
    base_metadata = dict(metadata or {})
    pieces = active.create_documents([text], metadatas=[base_metadata])

    chunks: list[Chunk] = []
    for piece in pieces:
        content = _clean(piece.page_content)
        if len(content) < MIN_CHUNK_CHARS:
            continue

        index = len(chunks)
        start = int(piece.metadata.get("start_index", 0))
        chunks.append(
            Chunk(
                chunk_id=build_chunk_id(document_id, index),
                document_id=document_id,
                chunk_index=index,
                content=content,
                metadata={
                    **base_metadata,
                    **{k: v for k, v in piece.metadata.items() if k != "start_index"},
                    "start_char": start,
                    "end_char": start + len(piece.page_content),
                    "char_count": len(content),
                },
            )
        )

    if not chunks:
        raise ChunkingError(
            f"Document '{document_id}' produced no chunks above {MIN_CHUNK_CHARS} characters"
        )

    for chunk in chunks:
        chunk.metadata["total_chunks"] = len(chunks)

    return chunks


def chunk_markdown(
    text: str,
    *,
    document_id: str,
    metadata: dict[str, Any] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split Markdown along headers first, then recursively within each section."""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=MARKDOWN_HEADERS, strip_headers=False
    )
    try:
        sections = header_splitter.split_text(text)
    except Exception as exc:
        logger.warning(
            "markdown header split failed; falling back to recursive splitting",
            extra={"document_id": document_id, "error": str(exc)},
        )
        return chunk_text(
            text,
            document_id=document_id,
            metadata=metadata,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    if not sections:
        return chunk_text(
            text,
            document_id=document_id,
            metadata=metadata,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    splitter = build_splitter(chunk_size, chunk_overlap)
    base_metadata = dict(metadata or {})
    chunks: list[Chunk] = []

    for section in sections:
        section_metadata = {**base_metadata, **section.metadata}
        for piece in splitter.split_text(section.page_content):
            content = _clean(piece)
            if len(content) < MIN_CHUNK_CHARS:
                continue
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=build_chunk_id(document_id, index),
                    document_id=document_id,
                    chunk_index=index,
                    content=content,
                    metadata={**section_metadata, "char_count": len(content)},
                )
            )

    if not chunks:
        raise ChunkingError(f"Markdown document '{document_id}' produced no usable chunks")

    for chunk in chunks:
        chunk.metadata["total_chunks"] = len(chunks)
    return chunks


def chunk_parsed_document(
    document: ParsedDocument,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    splitter: RecursiveCharacterTextSplitter | None = None,
) -> list[Chunk]:
    """Chunk a :class:`ParsedDocument`, preserving its title and metadata."""
    metadata = {
        **document.metadata,
        "document_id": document.document_id,
        "title": document.title,
    }

    if str(metadata.get("file_format", "")) == "markdown":
        chunks = chunk_markdown(
            document.content,
            document_id=document.document_id,
            metadata=metadata,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    else:
        chunks = chunk_text(
            document.content,
            document_id=document.document_id,
            metadata=metadata,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            splitter=splitter,
        )

    logger.debug(
        "chunked document",
        extra={
            "document_id": document.document_id,
            "chunks": len(chunks),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
    )
    return chunks


def chunk_documents(
    documents: Iterable[ParsedDocument],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    skip_errors: bool = True,
) -> list[Chunk]:
    """Chunk many parsed documents with a single shared splitter instance."""
    splitter = build_splitter(chunk_size, chunk_overlap)
    all_chunks: list[Chunk] = []

    for document in documents:
        try:
            all_chunks.extend(
                chunk_parsed_document(
                    document,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    splitter=splitter,
                )
            )
        except ChunkingError as exc:
            if not skip_errors:
                raise
            logger.warning(
                "skipping document during chunking",
                extra={"document_id": document.document_id, "error": str(exc)},
            )

    logger.info(
        "chunking complete",
        extra={
            "total_chunks": len(all_chunks),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
    )
    return all_chunks


def deduplicate_chunks(chunks: Sequence[Chunk]) -> list[Chunk]:
    """Drop chunks whose content hash has already been seen."""
    seen: set[str] = set()
    unique: list[Chunk] = []
    for chunk in chunks:
        digest = chunk.content_hash
        if digest in seen:
            continue
        seen.add(digest)
        unique.append(chunk)

    removed = len(chunks) - len(unique)
    if removed:
        logger.info("removed duplicate chunks", extra={"removed": removed})
    return unique


__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "MIN_CHUNK_CHARS",
    "SEPARATORS",
    "Chunk",
    "ChunkingError",
    "build_chunk_id",
    "build_splitter",
    "chunk_documents",
    "chunk_markdown",
    "chunk_parsed_document",
    "chunk_text",
    "deduplicate_chunks",
]