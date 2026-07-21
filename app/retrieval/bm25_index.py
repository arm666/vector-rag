from __future__ import annotations

import pickle
import re
import threading
from functools import lru_cache

from rank_bm25 import BM25Okapi

from app.core.config import settings

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """In-memory BM25 index over chunk text, persisted to disk as a pickle."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chunk_ids: list[str] = []
        self._document_ids: list[str] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._load()

    def _load(self) -> None:
        path = settings.bm25_index_path
        if path.exists():
            with path.open("rb") as f:
                state = pickle.load(f)
            self._chunk_ids = state["chunk_ids"]
            self._document_ids = state["document_ids"]
            self._tokenized_corpus = state["tokenized_corpus"]
            if self._tokenized_corpus:
                self._bm25 = BM25Okapi(self._tokenized_corpus)

    def _persist(self) -> None:
        settings.bm25_index_path.parent.mkdir(parents=True, exist_ok=True)
        with settings.bm25_index_path.open("wb") as f:
            pickle.dump(
                {
                    "chunk_ids": self._chunk_ids,
                    "document_ids": self._document_ids,
                    "tokenized_corpus": self._tokenized_corpus,
                },
                f,
            )

    def add(self, chunk_ids: list[str], document_id: str, texts: list[str]) -> None:
        with self._lock:
            self._chunk_ids.extend(chunk_ids)
            self._document_ids.extend([document_id] * len(chunk_ids))
            self._tokenized_corpus.extend(_tokenize(t) for t in texts)
            self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None
            self._persist()

    def delete_document(self, document_id: str) -> None:
        with self._lock:
            keep = [i for i, d in enumerate(self._document_ids) if d != document_id]
            self._chunk_ids = [self._chunk_ids[i] for i in keep]
            self._document_ids = [self._document_ids[i] for i in keep]
            self._tokenized_corpus = [self._tokenized_corpus[i] for i in keep]
            self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None
            self._persist()

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(zip(self._chunk_ids, scores), key=lambda x: x[1], reverse=True)
        return [(cid, score) for cid, score in ranked[:top_k] if score > 0]


@lru_cache(maxsize=1)
def get_bm25_index() -> BM25Index:
    return BM25Index()
