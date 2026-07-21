from __future__ import annotations

from collections.abc import AsyncIterator
from functools import lru_cache

import ollama

from app.core.config import settings

_RAG_SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the provided context excerpts from the user's uploaded documents.

Rules:
- If the answer is not contained in the context, say you don't know based on the provided documents. Do not make anything up.
- Cite sources inline using the bracketed tags given with each excerpt, e.g. [1], [2].
- Be concise and direct."""


class OllamaClient:
    def __init__(self, host: str, model: str) -> None:
        self._model = model
        self._client = ollama.AsyncClient(host=host)
        self._sync_client = ollama.Client(host=host)

    def build_rag_messages(
        self,
        question: str,
        context_blocks: list[str],
        history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        context = "\n\n".join(context_blocks) if context_blocks else "(no relevant context found)"
        user_content = f"Context:\n{context}\n\nQuestion: {question}"
        messages = [{"role": "system", "content": _RAG_SYSTEM_PROMPT}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_content})
        return messages

    async def stream_chat(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        stream = await self._client.chat(model=self._model, messages=messages, stream=True)
        async for chunk in stream:
            content = chunk.get("message", {}).get("content", "")
            if content:
                yield content

    def generate_query_variants(self, question: str, n: int) -> list[str]:
        prompt = (
            f"Generate {n} alternative phrasings of the following question, one per line, "
            "no numbering, no extra commentary. The phrasings should preserve the original "
            f"meaning but vary the wording so a search engine finds more relevant results.\n\n"
            f"Question: {question}"
        )
        try:
            response = self._sync_client.generate(model=self._model, prompt=prompt, stream=False)
            lines = [line.strip("-• \t") for line in response["response"].splitlines()]
            variants = [line for line in lines if line]
            return variants[:n]
        except Exception:
            return []


@lru_cache(maxsize=1)
def get_ollama_client() -> OllamaClient:
    return OllamaClient(settings.ollama_host, settings.ollama_model)
