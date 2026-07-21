from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import chromadb
import numpy as np

from app.core.config import settings

_COLLECTION_NAME = "documents"


@dataclass
class VectorRecord:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    embedding: np.ndarray | None = None
    distance: float | None = None


class VectorStore:
    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def add(
        self,
        chunk_ids: list[str],
        embeddings: np.ndarray,
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not chunk_ids:
            return
        self._collection.add(
            ids=chunk_ids,
            embeddings=embeddings.tolist(),
            documents=documents,
            metadatas=metadatas,
        )

    def query(self, embedding: np.ndarray, top_k: int) -> list[VectorRecord]:
        result = self._collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        if not result["ids"] or not result["ids"][0]:
            return []
        return [
            VectorRecord(
                chunk_id=chunk_id,
                text=doc,
                metadata=meta,
                distance=dist,
            )
            for chunk_id, doc, meta, dist in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]

    def get_by_ids(self, chunk_ids: list[str]) -> list[VectorRecord]:
        if not chunk_ids:
            return []
        result = self._collection.get(ids=chunk_ids, include=["documents", "metadatas", "embeddings"])
        records = {
            chunk_id: VectorRecord(
                chunk_id=chunk_id,
                text=doc,
                metadata=meta,
                embedding=np.array(emb),
            )
            for chunk_id, doc, meta, emb in zip(
                result["ids"], result["documents"], result["metadatas"], result["embeddings"]
            )
        }
        # Preserve the order the caller asked for.
        return [records[cid] for cid in chunk_ids if cid in records]

    def delete_document(self, document_id: str) -> None:
        self._collection.delete(where={"document_id": document_id})

    def list_documents(self) -> list[dict[str, Any]]:
        result = self._collection.get(include=["metadatas"])
        seen: dict[str, dict[str, Any]] = {}
        for meta in result["metadatas"]:
            doc_id = meta["document_id"]
            if doc_id not in seen:
                seen[doc_id] = {
                    "document_id": doc_id,
                    "filename": meta["filename"],
                    "language": meta.get("language", "unknown"),
                    "num_chunks": 0,
                }
            seen[doc_id]["num_chunks"] += 1
        return list(seen.values())


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    return VectorStore()
