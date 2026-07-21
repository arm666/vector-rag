from __future__ import annotations

import numpy as np

from app.core.config import settings
from app.core.logging import get_logger
from app.embeddings.embedder import get_embedder
from app.generation.ollama_client import OllamaClient
from app.models.schemas import SourceChunk
from app.retrieval.bm25_index import get_bm25_index
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.mmr import mmr
from app.retrieval.multi_query import expand_query
from app.retrieval.reranker import get_reranker
from app.retrieval.vector_store import VectorRecord, get_vector_store

logger = get_logger(__name__)


def retrieve(question: str, ollama_client: OllamaClient) -> list[VectorRecord]:
    embedder = get_embedder()
    vector_store = get_vector_store()
    bm25_index = get_bm25_index()

    queries = expand_query(question, ollama_client, settings.multi_query_count)
    logger.info("retrieval.query_variants", question=question, variants=queries)

    rankings: list[list[str]] = []
    for q in queries:
        query_embedding = embedder.embed_query(q)
        vector_hits = vector_store.query(query_embedding, settings.candidate_k)
        rankings.append([hit.chunk_id for hit in vector_hits])

        bm25_hits = bm25_index.search(q, settings.candidate_k)
        rankings.append([chunk_id for chunk_id, _ in bm25_hits])

    fused = reciprocal_rank_fusion(rankings)
    if not fused:
        return []

    candidate_ids = [chunk_id for chunk_id, _ in fused[: settings.candidate_k]]
    candidates = vector_store.get_by_ids(candidate_ids)
    if not candidates:
        return []

    query_embedding = embedder.embed_query(question)
    candidate_embeddings = np.array([c.embedding for c in candidates])
    ordered_ids = mmr(
        query_embedding,
        [c.chunk_id for c in candidates],
        candidate_embeddings,
        top_k=min(settings.mmr_k, len(candidates)),
        lambda_mult=settings.mmr_lambda,
    )
    by_id = {c.chunk_id: c for c in candidates}
    mmr_ordered = [by_id[cid] for cid in ordered_ids]

    reranker = get_reranker()
    texts = [c.text for c in mmr_ordered]
    reranked = reranker.rerank(question, texts, top_k=min(settings.top_k, len(mmr_ordered)))

    results = []
    for idx, score in reranked:
        record = mmr_ordered[idx]
        record.distance = score
        results.append(record)
    return results


def to_source_chunks(records: list[VectorRecord]) -> list[SourceChunk]:
    return [
        SourceChunk(
            document_id=r.metadata["document_id"],
            filename=r.metadata["filename"],
            chunk_index=r.metadata["chunk_index"],
            text=r.text,
            score=r.distance or 0.0,
        )
        for r in records
    ]


def build_context_blocks(records: list[VectorRecord]) -> list[str]:
    blocks = []
    for i, r in enumerate(records, start=1):
        blocks.append(f"[{i}] (source: {r.metadata['filename']}, chunk {r.metadata['chunk_index']})\n{r.text}")
    return blocks
