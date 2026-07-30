"""ASGI application factory and entrypoint for NovaCart Intelligence."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, ORJSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api import auth, health, chat, ingest
from app.core.config import Settings, get_settings
from app.core.logging import bind_request_id, configure_logging, get_logger

logger = get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
PROCESS_TIME_HEADER = "X-Process-Time-Ms"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage startup and shutdown of long-lived resources."""
    settings: Settings = app.state.settings
    logger.info(
        "starting application",
        extra={
            "environment": settings.ENVIRONMENT,
            "version": settings.APP_VERSION,
            "gemini_model": settings.GEMINI_MODEL,
            "embedding_model": settings.EMBEDDING_MODEL_NAME,
            "chroma_directory": str(settings.CHROMA_PERSIST_DIRECTORY),
        },
    )
    app.state.started_at = time.time()
    try:
        yield
    finally:
        logger.info(
            "shutting down application",
            extra={"uptime_seconds": round(time.time() - app.state.started_at, 3)},
        )


def _register_middleware(app: FastAPI, settings: Settings) -> None:
    """Attach middleware. Order matters: the last added runs first."""
    app.add_middleware(GZipMiddleware, minimum_size=1_024)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ALLOW_ORIGINS,
        allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
        allow_methods=settings.CORS_ALLOW_METHODS,
        allow_headers=settings.CORS_ALLOW_HEADERS,
        expose_headers=[REQUEST_ID_HEADER, PROCESS_TIME_HEADER],
    )

    if settings.TRUSTED_HOSTS and settings.TRUSTED_HOSTS != ["*"]:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.TRUSTED_HOSTS)

    @app.middleware("http")
    async def correlation_and_access_log(
        request: Request,
        call_next: Callable[[Request], Awaitable[JSONResponse]],
    ) -> JSONResponse:
        request_id, token = bind_request_id(request.headers.get(REQUEST_ID_HEADER))
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "unhandled exception during request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "client": request.client.host if request.client else None,
                },
            )
            raise
        else:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            response.headers[REQUEST_ID_HEADER] = request_id
            response.headers[PROCESS_TIME_HEADER] = f"{elapsed_ms}"
            logger.info(
                "request completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "query": request.url.query or None,
                    "status_code": response.status_code,
                    "duration_ms": elapsed_ms,
                    "client": request.client.host if request.client else None,
                },
            )
            return response
        finally:
            token.var.reset(token)


def _register_exception_handlers(app: FastAPI, settings: Settings) -> None:
    """Normalize error responses into a single envelope shape."""

    def _envelope(
        request: Request, code: str, message: str, status_code: int, **extra: object
    ) -> ORJSONResponse:
        body: dict[str, object] = {
            "error": {
                "code": code,
                "message": message,
                "request_id": getattr(request.state, "request_id", None),
                "path": request.url.path,
            }
        }
        if extra:
            body["error"].update(extra)  # type: ignore[union-attr]
        return ORJSONResponse(status_code=status_code, content=body)

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> ORJSONResponse:
        response = _envelope(
            request, "http_error", str(exc.detail), exc.status_code
        )
        for key, value in (exc.headers or {}).items():
            response.headers[key] = value
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> ORJSONResponse:
        return _envelope(
            request,
            "validation_error",
            "Request payload failed validation",
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            details=exc.errors(),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> ORJSONResponse:
        logger.exception("internal server error", extra={"path": request.url.path})
        message = (
            "An internal error occurred"
            if settings.is_production
            else f"{type(exc).__name__}: {exc}"
        )
        return _envelope(
            request,
            "internal_error",
            message,
            status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


def _register_routers(app: FastAPI, settings: Settings) -> None:
    app.include_router(health.router, prefix=settings.API_V1_PREFIX)
    app.include_router(auth.router, prefix=settings.API_V1_PREFIX)
    app.include_router(chat.router, prefix=settings.API_V1_PREFIX)
    app.include_router(ingest.router, prefix=settings.API_V1_PREFIX)

    app.include_router(health.router, include_in_schema=False)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application."""
    resolved = settings or get_settings()
    configure_logging(resolved)

    app = FastAPI(
        title=resolved.APP_NAME,
        description=resolved.APP_DESCRIPTION,
        version=resolved.APP_VERSION,
        debug=resolved.DEBUG,
        docs_url=resolved.docs_url,
        redoc_url=resolved.redoc_url,
        openapi_url=resolved.openapi_url,
        default_response_class=ORJSONResponse,
        lifespan=lifespan,
        contact={"name": "NovaCart Platform Engineering"},
        license_info={"name": "Proprietary"},
    )

    @app.get("/", tags=["Root"])
    async def root():
        return {
            "message": resolved.APP_NAME,
            "version": resolved.APP_VERSION,
            "docs": resolved.docs_url,
            "redoc": resolved.redoc_url,
            "openapi": resolved.openapi_url,
            "health": f"{resolved.API_V1_PREFIX}/health",
        }

    app.state.settings = resolved

    _register_middleware(app, resolved)
    _register_exception_handlers(app, resolved)
    _register_routers(app, resolved)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    _settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=_settings.HOST,
        port=_settings.PORT,
        workers=1 if _settings.DEBUG else _settings.WORKERS,
        reload=_settings.DEBUG,
        log_config=None,
        access_log=False,
    )