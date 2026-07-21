from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    language: str
    num_chunks: int
    size_bytes: int


class UploadResponse(BaseModel):
    document: DocumentInfo
    message: str = "Document ingested successfully."


class ChatMessage(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)


class SourceChunk(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float


class ErrorResponse(BaseModel):
    detail: str
