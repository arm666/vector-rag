from __future__ import annotations

from app.generation.ollama_client import OllamaClient


def expand_query(question: str, ollama_client: OllamaClient, n: int) -> list[str]:
    """Returns the original question plus up to n LLM-generated paraphrases."""
    variants = ollama_client.generate_query_variants(question, n)
    all_queries = [question] + [v for v in variants if v.lower() != question.lower()]
    # De-duplicate while preserving order.
    seen: set[str] = set()
    deduped = []
    for q in all_queries:
        key = q.lower().strip()
        if key not in seen:
            seen.add(key)
            deduped.append(q)
    return deduped
