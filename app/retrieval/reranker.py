from __future__ import annotations

from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.core.config import settings


class Reranker:
    def __init__(self, model_name: str) -> None:
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[str], top_k: int) -> list[tuple[int, float]]:
        """Returns (index_into_candidates, score) pairs, sorted best-first."""
        if not candidates:
            return []
        pairs = [(query, c) for c in candidates]
        scores = self._model.predict(pairs)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(idx, float(score)) for idx, score in ranked[:top_k]]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker(settings.reranker_model)
