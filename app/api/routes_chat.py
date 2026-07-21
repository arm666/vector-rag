from __future__ import annotations

import json

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.core.logging import get_logger
from app.generation.ollama_client import get_ollama_client
from app.models.schemas import ChatRequest
from app.rag.retrieval_pipeline import build_context_blocks, retrieve, to_source_chunks

router = APIRouter(tags=["chat"])
logger = get_logger(__name__)


def _sse(event: str, data: dict | list) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/api/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    ollama_client = get_ollama_client()

    async def event_stream():
        try:
            records = retrieve(request.message, ollama_client)
        except Exception:
            logger.exception("chat.retrieval_failed")
            yield _sse("error", {"detail": "Retrieval failed. Is Ollama running?"})
            return

        sources = to_source_chunks(records)
        yield _sse("sources", [s.model_dump() for s in sources])

        context_blocks = build_context_blocks(records)
        history = [{"role": m.role, "content": m.content} for m in request.history]
        messages = ollama_client.build_rag_messages(request.message, context_blocks, history)

        try:
            async for token in ollama_client.stream_chat(messages):
                yield _sse("token", {"text": token})
        except Exception:
            logger.exception("chat.generation_failed")
            yield _sse("error", {"detail": "Generation failed. Is Ollama running and is the model pulled?"})
            return

        yield _sse("done", {})

    return StreamingResponse(event_stream(), media_type="text/event-stream")
