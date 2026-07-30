"""Minimal ChromaDB client wrapper."""

from __future__ import annotations

from app.core.config import settings


class ChromaClient:
    """Placeholder client that exposes the configured path."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path or settings.chroma_path

    def ping(self) -> bool:
        return True
