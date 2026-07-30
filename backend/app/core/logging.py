"""Structured logging for NovaCart Intelligence.

Emits machine-parseable JSON in deployed environments and human-readable
lines locally. Request-scoped correlation identifiers are propagated via
``contextvars`` so every log record produced while handling a request
carries the same ``request_id``.
"""

from __future__ import annotations

import json
import logging
import logging.config
import sys
import uuid
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from typing import Any, Final

from app.core.config import Settings, get_settings

_request_id_ctx: ContextVar[str | None] = ContextVar("novacart_request_id", default=None)
_user_id_ctx: ContextVar[str | None] = ContextVar("novacart_user_id", default=None)

_RESERVED_RECORD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "args", "asctime", "created", "exc_info", "exc_text", "filename",
        "funcName", "levelname", "levelno", "lineno", "message", "module",
        "msecs", "msg", "name", "pathname", "process", "processName",
        "relativeCreated", "stack_info", "stacklevel", "taskName", "thread",
        "threadName",
    }
)


def new_request_id() -> str:
    """Generate a fresh correlation identifier."""
    return uuid.uuid4().hex


def bind_request_id(request_id: str | None = None) -> tuple[str, Token[str | None]]:
    """Bind a correlation id to the current context, returning it and its reset token."""
    resolved = request_id or new_request_id()
    return resolved, _request_id_ctx.set(resolved)


def bind_user_id(user_id: str | None) -> Token[str | None]:
    """Bind the authenticated subject to the current context."""
    return _user_id_ctx.set(user_id)


def get_request_id() -> str | None:
    """Return the correlation id bound to the current context, if any."""
    return _request_id_ctx.get()


def get_user_id() -> str | None:
    """Return the subject bound to the current context, if any."""
    return _user_id_ctx.get()


class ContextFilter(logging.Filter):
    """Attach contextual identifiers and static service metadata to records."""

    def __init__(self, service: str, version: str, environment: str) -> None:
        super().__init__()
        self._service = service
        self._version = version
        self._environment = environment

    def filter(self, record: logging.LogRecord) -> bool:
        record.service = self._service
        record.version = self._version
        record.environment = self._environment
        record.request_id = _request_id_ctx.get() or "-"
        record.user_id = _user_id_ctx.get() or "-"
        return True


class JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON documents."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "service": getattr(record, "service", "-"),
            "version": getattr(record, "version", "-"),
            "environment": getattr(record, "environment", "-"),
            "request_id": getattr(record, "request_id", "-"),
            "user_id": getattr(record, "user_id", "-"),
            "source": {
                "module": record.module,
                "function": record.funcName,
                "line": record.lineno,
            },
            "process": record.process,
            "thread": record.threadName,
        }

        for key, value in record.__dict__.items():
            if key in _RESERVED_RECORD_KEYS or key in payload:
                continue
            if key.startswith("_"):
                continue
            payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)

        return json.dumps(payload, default=str, ensure_ascii=False)


def _build_config(settings: Settings) -> dict[str, Any]:
    handlers: dict[str, Any] = {
        "default": {
            "class": "logging.StreamHandler",
            "level": settings.LOG_LEVEL,
            "formatter": settings.LOG_FORMAT,
            "filters": ["context"],
            "stream": sys.stdout,
        }
    }
    active_handlers = ["default"]

    if settings.LOG_FILE is not None:
        settings.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        handlers["file"] = {
            "class": "logging.handlers.RotatingFileHandler",
            "level": settings.LOG_LEVEL,
            "formatter": "json",
            "filters": ["context"],
            "filename": str(settings.LOG_FILE),
            "maxBytes": 10 * 1024 * 1024,
            "backupCount": 5,
            "encoding": "utf-8",
        }
        active_handlers.append("file")

    return {
        "version": 1,
        "disable_existing_loggers": False,
        "filters": {
            "context": {
                "()": ContextFilter,
                "service": settings.APP_NAME,
                "version": settings.APP_VERSION,
                "environment": settings.ENVIRONMENT,
            }
        },
        "formatters": {
            "json": {"()": JsonFormatter},
            "console": {
                "format": (
                    "%(asctime)s | %(levelname)-8s | %(name)s | "
                    "req=%(request_id)s user=%(user_id)s | %(message)s"
                ),
                "datefmt": "%Y-%m-%dT%H:%M:%S%z",
            },
        },
        "handlers": handlers,
        "root": {"level": settings.LOG_LEVEL, "handlers": active_handlers},
        "loggers": {
            "app": {"level": settings.LOG_LEVEL, "handlers": active_handlers, "propagate": False},
            "uvicorn": {"level": settings.LOG_LEVEL, "handlers": active_handlers, "propagate": False},
            "uvicorn.error": {"level": settings.LOG_LEVEL, "handlers": active_handlers, "propagate": False},
            "uvicorn.access": {"level": "WARNING", "handlers": active_handlers, "propagate": False},
            "httpx": {"level": "WARNING", "handlers": active_handlers, "propagate": False},
            "chromadb": {"level": "WARNING", "handlers": active_handlers, "propagate": False},
            "sentence_transformers": {"level": "WARNING", "handlers": active_handlers, "propagate": False},
            "langchain": {"level": "WARNING", "handlers": active_handlers, "propagate": False},
            "langchain_google_genai": {"level": "WARNING", "handlers": active_handlers, "propagate": False},
        },
    }


def configure_logging(settings: Settings | None = None) -> None:
    """Install the application-wide logging configuration."""
    resolved = settings or get_settings()
    logging.config.dictConfig(_build_config(resolved))
    logging.captureWarnings(True)


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced application logger."""
    return logging.getLogger(name if name.startswith("app") else f"app.{name}")


__all__ = [
    "ContextFilter",
    "JsonFormatter",
    "bind_request_id",
    "bind_user_id",
    "configure_logging",
    "get_logger",
    "get_request_id",
    "get_user_id",
    "new_request_id",
]