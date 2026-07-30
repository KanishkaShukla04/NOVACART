from pathlib import Path

from fastapi import APIRouter, HTTPException, status

from app.ingestion.indexer import ingest_directory, ingest_file
from app.models.request_models import IngestDocumentRequest
from app.models.response_models import IngestionResponse

router = APIRouter(prefix="/ingest", tags=["Ingestion"])


@router.post("", response_model=IngestionResponse)
async def ingest(request: IngestDocumentRequest) -> IngestionResponse:
    path = Path(request.source_path)

    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Path does not exist: {path}",
        )

    stats = ingest_directory(path) if path.is_dir() else ingest_file(path)

    return IngestionResponse(
        success=stats.documents_failed == 0,
        message=(
            "Ingestion completed"
            if stats.documents_failed == 0
            else "Ingestion completed with errors"
        ),
        document_count=stats.documents_processed,
    )