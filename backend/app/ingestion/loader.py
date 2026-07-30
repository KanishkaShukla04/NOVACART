"""Filesystem loaders for NovaCart Intelligence.

Discovers source files, dispatches them to the appropriate parser and yields
:class:`RawDocument` objects carrying the extracted text plus provenance
metadata.
"""

from __future__ import annotations

import hashlib
import mimetypes
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from app.core.logging import get_logger

logger = get_logger(__name__)

MAX_FILE_SIZE_BYTES: Final[int] = 100 * 1024 * 1024


class FileFormat(StrEnum):
    """Source formats understood by the ingestion pipeline."""

    PDF = "pdf"
    TXT = "txt"
    MARKDOWN = "markdown"
    JSON = "json"
    CSV = "csv"


EXTENSION_MAP: Final[dict[str, FileFormat]] = {
    ".pdf": FileFormat.PDF,
    ".txt": FileFormat.TXT,
    ".text": FileFormat.TXT,
    ".log": FileFormat.TXT,
    ".md": FileFormat.MARKDOWN,
    ".markdown": FileFormat.MARKDOWN,
    ".mdx": FileFormat.MARKDOWN,
    ".json": FileFormat.JSON,
    ".jsonl": FileFormat.JSON,
    ".ndjson": FileFormat.JSON,
    ".csv": FileFormat.CSV,
    ".tsv": FileFormat.CSV,
}

SUPPORTED_EXTENSIONS: Final[frozenset[str]] = frozenset(EXTENSION_MAP)


class UnsupportedFormatError(ValueError):
    """Raised when a file extension has no registered parser."""


class DocumentLoadError(RuntimeError):
    """Raised when a file exists but cannot be read."""


@dataclass(slots=True)
class RawDocument:
    """A source file resolved to bytes/text with provenance metadata."""

    source_path: Path
    file_format: FileFormat
    raw_bytes: bytes
    size_bytes: int
    checksum: str
    modified_at: datetime
    encoding: str = "utf-8"
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def document_id(self) -> str:
        """Deterministic identifier derived from the file stem and checksum."""
        stem = "".join(
            ch if ch.isalnum() or ch in "._-" else "-" for ch in self.source_path.stem
        ).strip("-")[:64]
        return f"{stem or 'doc'}-{self.checksum[:12]}"

    @property
    def title(self) -> str:
        return self.source_path.stem.replace("_", " ").replace("-", " ").strip() or "Untitled"

    def decode(self) -> str:
        """Decode ``raw_bytes`` to text, falling back to a lenient codec."""
        for codec in (self.encoding, "utf-8", "utf-8-sig", "latin-1"):
            try:
                return self.raw_bytes.decode(codec)
            except (UnicodeDecodeError, LookupError):
                continue
        return self.raw_bytes.decode("utf-8", errors="replace")

    def to_metadata(self) -> dict[str, Any]:
        """Provenance fields merged into every derived chunk's metadata."""
        return {
            "source_uri": str(self.source_path),
            "file_name": self.source_path.name,
            "file_format": str(self.file_format),
            "size_bytes": self.size_bytes,
            "checksum": self.checksum,
            "modified_at": self.modified_at.isoformat(timespec="seconds"),
            **self.extra_metadata,
        }


def detect_format(path: Path) -> FileFormat:
    """Resolve the :class:`FileFormat` for ``path`` by extension, then MIME type."""
    suffix = path.suffix.lower()
    if suffix in EXTENSION_MAP:
        return EXTENSION_MAP[suffix]

    guessed, _ = mimetypes.guess_type(path.name)
    mime_map = {
        "application/pdf": FileFormat.PDF,
        "application/json": FileFormat.JSON,
        "text/csv": FileFormat.CSV,
        "text/markdown": FileFormat.MARKDOWN,
        "text/plain": FileFormat.TXT,
    }
    if guessed in mime_map:
        return mime_map[guessed]

    raise UnsupportedFormatError(
        f"Unsupported file type '{suffix or path.name}'. "
        f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


def load_file(
    path: str | os.PathLike[str],
    *,
    extra_metadata: dict[str, Any] | None = None,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> RawDocument:
    """Read a single file into a :class:`RawDocument`."""
    resolved = Path(path).expanduser().resolve()

    if not resolved.exists():
        raise DocumentLoadError(f"File not found: {resolved}")
    if not resolved.is_file():
        raise DocumentLoadError(f"Not a regular file: {resolved}")

    stat = resolved.stat()
    if stat.st_size == 0:
        raise DocumentLoadError(f"File is empty: {resolved}")
    if stat.st_size > max_size_bytes:
        raise DocumentLoadError(
            f"File exceeds the {max_size_bytes / 1_048_576:.0f} MiB limit: {resolved}"
        )

    file_format = detect_format(resolved)

    try:
        raw_bytes = resolved.read_bytes()
    except OSError as exc:
        raise DocumentLoadError(f"Failed to read {resolved}: {exc}") from exc

    document = RawDocument(
        source_path=resolved,
        file_format=file_format,
        raw_bytes=raw_bytes,
        size_bytes=stat.st_size,
        checksum=hashlib.sha256(raw_bytes).hexdigest(),
        modified_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc),
        extra_metadata=dict(extra_metadata or {}),
    )
    logger.debug(
        "loaded file",
        extra={
            "path": str(resolved),
            "format": str(file_format),
            "size_bytes": stat.st_size,
        },
    )
    return document


def discover_files(
    directory: str | os.PathLike[str],
    *,
    recursive: bool = True,
    formats: Sequence[FileFormat] | None = None,
    exclude_patterns: Sequence[str] = (".*", "__pycache__", "node_modules"),
) -> list[Path]:
    """Return every supported file beneath ``directory``, sorted deterministically."""
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise DocumentLoadError(f"Not a directory: {root}")

    allowed = set(formats) if formats else set(FileFormat)
    pattern = "**/*" if recursive else "*"
    matches: list[Path] = []

    for candidate in root.glob(pattern):
        if not candidate.is_file():
            continue
        if any(part.startswith(".") or part in exclude_patterns for part in candidate.parts):
            continue
        try:
            if detect_format(candidate) in allowed:
                matches.append(candidate)
        except UnsupportedFormatError:
            continue

    logger.info(
        "discovered source files",
        extra={"directory": str(root), "count": len(matches), "recursive": recursive},
    )
    return sorted(matches)


def load_directory(
    directory: str | os.PathLike[str],
    *,
    recursive: bool = True,
    formats: Sequence[FileFormat] | None = None,
    extra_metadata: dict[str, Any] | None = None,
    skip_errors: bool = True,
) -> Iterator[RawDocument]:
    """Lazily yield a :class:`RawDocument` for every supported file in ``directory``."""
    for path in discover_files(directory, recursive=recursive, formats=formats):
        try:
            yield load_file(path, extra_metadata=extra_metadata)
        except (DocumentLoadError, UnsupportedFormatError) as exc:
            if not skip_errors:
                raise
            logger.warning("skipping file", extra={"path": str(path), "error": str(exc)})


def load_bytes(
    payload: bytes,
    *,
    file_name: str,
    extra_metadata: dict[str, Any] | None = None,
) -> RawDocument:
    """Wrap an in-memory upload (e.g. a FastAPI ``UploadFile``) as a document."""
    if not payload:
        raise DocumentLoadError("Uploaded payload is empty")

    virtual_path = Path(file_name)
    return RawDocument(
        source_path=virtual_path,
        file_format=detect_format(virtual_path),
        raw_bytes=payload,
        size_bytes=len(payload),
        checksum=hashlib.sha256(payload).hexdigest(),
        modified_at=datetime.now(tz=timezone.utc),
        extra_metadata={"upload": True, **(extra_metadata or {})},
    )


__all__ = [
    "EXTENSION_MAP",
    "MAX_FILE_SIZE_BYTES",
    "SUPPORTED_EXTENSIONS",
    "DocumentLoadError",
    "FileFormat",
    "RawDocument",
    "UnsupportedFormatError",
    "detect_format",
    "discover_files",
    "load_bytes",
    "load_directory",
    "load_file",
]