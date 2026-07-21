from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.logging import get_logger
from app.models.schemas import UploadResponse
from app.rag.ingestion_pipeline import IngestionError, ingest_file
from app.retrieval.bm25_index import get_bm25_index
from app.retrieval.vector_store import get_vector_store

router = APIRouter(tags=["documents"])
logger = get_logger(__name__)


@router.post("/api/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    content = await file.read()
    try:
        document = ingest_file(file.filename or "upload", content)
    except IngestionError as exc:
        logger.warning("upload.rejected", filename=file.filename, reason=str(exc))
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return UploadResponse(document=document)


@router.get("/api/documents")
def list_documents() -> list[dict]:
    return get_vector_store().list_documents()


@router.delete("/api/documents/{document_id}")
def delete_document(document_id: str) -> dict:
    get_vector_store().delete_document(document_id)
    get_bm25_index().delete_document(document_id)
    return {"deleted": document_id}
