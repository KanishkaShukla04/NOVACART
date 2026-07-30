"""Route registration helpers."""

from app.api.chat import create_chat_response
from app.api.health import get_health
from app.api.ingest import run_ingestion
from app.models.request_models import ChatRequest, IngestRequest
from app.models.response_models import ChatResponse, HealthResponse, IngestResponse


def build_routes() -> dict[str, object]:
    """Return simple route handlers for the app."""

    return {
        "health": get_health,
        "chat": lambda payload: create_chat_response(ChatRequest(**payload)),
        "ingest": lambda payload: run_ingestion(IngestRequest(**payload)),
    }
