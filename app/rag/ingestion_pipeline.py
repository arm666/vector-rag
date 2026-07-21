from __future__ import annotations

import uuid

from app.core.config import settings
from app.core.logging import get_logger
from app.embeddings.embedder import get_embedder
from app.ingestion.chunking import chunk_text
from app.ingestion.cleaning import clean_text
from app.ingestion.language import detect_language
from app.ingestion.loaders import load_document
from app.ingestion.moderation import moderate_text
from app.ingestion.validators import ValidatedFile, ValidationError, validate_upload
from app.models.schemas import DocumentInfo
from app.retrieval.bm25_index import get_bm25_index
from app.retrieval.vector_store import get_vector_store

logger = get_logger(__name__)


class IngestionError(ValueError):
    pass


def ingest_file(filename: str, content: bytes) -> DocumentInfo:
    try:
        validated: ValidatedFile = validate_upload(filename, content)
    except ValidationError as exc:
        raise IngestionError(str(exc)) from exc

    logger.info("ingestion.validated", filename=filename, size_bytes=len(content))

    raw_text = load_document(validated.extension, validated.content)
    cleaned = clean_text(raw_text)

    moderation = moderate_text(cleaned)
    if moderation.flagged:
        logger.warning("ingestion.moderation_flagged", filename=filename, categories=moderation.categories)
        raise IngestionError(
            f"Document rejected by content moderation (categories: {', '.join(moderation.categories)})."
        )

    language = detect_language(cleaned)
    chunks = chunk_text(cleaned, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise IngestionError("Document produced no usable text chunks after cleaning.")

    document_id = str(uuid.uuid4())
    chunk_ids = [f"{document_id}::{i}" for i in range(len(chunks))]
    metadatas = [
        {
            "document_id": document_id,
            "filename": filename,
            "chunk_index": i,
            "language": language,
        }
        for i in range(len(chunks))
    ]

    embeddings = get_embedder().embed_documents(chunks)

    get_vector_store().add(chunk_ids, embeddings, chunks, metadatas)
    get_bm25_index().add(chunk_ids, document_id, chunks)

    logger.info(
        "ingestion.completed",
        document_id=document_id,
        filename=filename,
        num_chunks=len(chunks),
        language=language,
    )

    return DocumentInfo(
        document_id=document_id,
        filename=filename,
        language=language,
        num_chunks=len(chunks),
        size_bytes=len(content),
    )
