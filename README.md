# vector-rag

A local-first, production-oriented **RAG (Retrieval-Augmented Generation)** system. Upload documents through a web chat UI, ask questions, and get answers grounded in your files — with **no data leaving your machine** (embeddings + LLM inference both run locally via Ollama / Sentence-Transformers).

> Status: **implemented (Phases 1-4 complete)**. All planned features below are built and verified end-to-end (upload → ingest → hybrid retrieval → rerank → streamed local generation).

---

## 1. Goals

- Chat with your own documents through a simple web UI.
- Upload files (starting with **`.pdf`**, `.txt` planned right after) and get them indexed automatically.
- Run **fully offline / local**: local embeddings, local vector DB, local LLM via [Ollama](https://ollama.com).
- Retrieval quality over raw simplicity: hybrid search, multi-query expansion, MMR diversity, cross-encoder reranking.
- Modular codebase — each pipeline stage is a swappable component, not a monolith script.

### Non-goals (for now)

- Multi-user auth / multi-tenant isolation.
- Cloud embedding/LLM providers (can be added later behind the same interface).
- File types beyond PDF/TXT (DOCX, HTML, images/OCR — later).
- Horizontal scaling / distributed vector store (Chroma is local/embedded to start).

---

## 2. High-level architecture

```mermaid
flowchart LR
    subgraph Client
        UI[Web Chat UI]
    end

    subgraph API["FastAPI backend"]
        UP[Upload endpoint]
        CH[Chat endpoint]
    end

    subgraph Ingestion["Ingestion pipeline"]
        VAL[File validation]
        LOAD["Document loading (PDF/TXT)"]
        MOD[Content moderation]
        LANG[Language detection]
        CLEAN[Text cleaning]
        CHUNK[Chunking]
        EMB[Sentence-Transformer embeddings]
    end

    subgraph Stores["Storage"]
        VDB[(ChromaDB)]
        BM25I[(BM25 index)]
    end

    subgraph Retrieval["Retrieval pipeline"]
        MQ[Multi-query expansion]
        HYB[Hybrid search: vector + BM25]
        MMR[MMR diversification]
        RR[CrossEncoder reranking]
    end

    LLM[Ollama local LLM]

    UI --> UP --> VAL --> LOAD --> MOD --> LANG --> CLEAN --> CHUNK --> EMB
    EMB --> VDB
    EMB --> BM25I

    UI --> CH --> MQ --> HYB
    VDB --> HYB
    BM25I --> HYB
    HYB --> MMR --> RR --> LLM --> CH --> UI
```

---

## 3. Tech stack

| Concern | Choice | Why |
|---|---|---|
| Backend / API | **FastAPI** + Uvicorn | async, typed, good for streaming chat responses |
| Frontend | Static HTML/CSS/JS served by FastAPI (fetch + SSE streaming) | zero build step, keeps the project single-process and easy to run locally |
| Document loading | `pypdf` (PDF), stdlib (TXT) | lightweight, no external services |
| File validation | extension + MIME sniff (`python-magic`) + size cap | reject malformed/oversized uploads before they hit the pipeline |
| Content moderation | local heuristic + Ollama-prompted classification pass | keep everything local; no third-party moderation API |
| Language detection | `langdetect` (or `fasttext` lid.176 if accuracy matters later) | tag chunks, allow filtering/routing later |
| Text cleaning | custom normalizer (whitespace, control chars, ligatures, hyphenation fixes from PDF extraction) | PDF text extraction is noisy — this materially affects retrieval quality |
| Chunking | recursive character/token splitter with overlap | balance context recall vs. embedding relevance |
| Embeddings | `sentence-transformers` (`BAAI/bge-small-en-v1.5` default) | fast, local, strong quality/size tradeoff. *Alternative: `embeddinggemma:latest` is already pulled in Ollama and could replace this to keep embeddings on the Ollama runtime too — tradeoff is losing the standalone Sentence-Transformer feature checklist item; kept as sentence-transformers per the stated feature list, revisit if you'd rather consolidate everything behind Ollama.* |
| Vector DB | **ChromaDB** (persistent, local on-disk) | embedded, no separate server to run |
| Lexical index | `rank_bm25` (BM25Okapi) | catches exact-term/keyword matches vector search misses |
| Hybrid retrieval | reciprocal rank fusion (RRF) over vector + BM25 results | more robust than either alone |
| Multi-query retrieval | Ollama-generated query paraphrases, fused results | improves recall for ambiguous questions |
| MMR | cosine-similarity-based MMR over the fused candidate set | reduces redundant chunks before reranking |
| Reranking | `CrossEncoder` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) | precision pass on the final top-k before generation |
| LLM generation | **Ollama** — `gemma4:latest` (already pulled locally) | local, no API keys, swappable model |
| Logging | `structlog` → JSON logs | structured, greppable, ready for future log aggregation |

---

## 4. Feature checklist

| Feature | Status | Where |
|---|---|---|
| 📄 Document loading (.txt, .pdf) | ✅ done | [`app/ingestion/loaders.py`](app/ingestion/loaders.py) |
| ✅ File validation | ✅ done | [`app/ingestion/validators.py`](app/ingestion/validators.py) |
| 🛡️ Content moderation | ✅ done | [`app/ingestion/moderation.py`](app/ingestion/moderation.py) |
| 🌍 Language detection | ✅ done | [`app/ingestion/language.py`](app/ingestion/language.py) |
| ✂️ Document chunking | ✅ done | [`app/ingestion/chunking.py`](app/ingestion/chunking.py) |
| 🧹 Text cleaning | ✅ done | [`app/ingestion/cleaning.py`](app/ingestion/cleaning.py) |
| 🧠 Sentence Transformer embeddings | ✅ done | [`app/embeddings/embedder.py`](app/embeddings/embedder.py) |
| 🗄️ ChromaDB vector database | ✅ done | [`app/retrieval/vector_store.py`](app/retrieval/vector_store.py) |
| 🔍 BM25 lexical indexing | ✅ done | [`app/retrieval/bm25_index.py`](app/retrieval/bm25_index.py) |
| 🔀 Hybrid Retrieval (Vector + BM25) | ✅ done | [`app/retrieval/hybrid.py`](app/retrieval/hybrid.py) |
| 🤖 Multi-Query Retrieval | ✅ done | [`app/retrieval/multi_query.py`](app/retrieval/multi_query.py) |
| 🎯 Maximal Marginal Relevance (MMR) | ✅ done | [`app/retrieval/mmr.py`](app/retrieval/mmr.py) |
| 📊 CrossEncoder reranking | ✅ done | [`app/retrieval/reranker.py`](app/retrieval/reranker.py) |
| 💬 Local LLM response generation (Ollama) | ✅ done | [`app/generation/ollama_client.py`](app/generation/ollama_client.py) |
| 🌐 Web chat interface + file upload | ✅ done | [`static/`](static/), [`app/api/`](app/api/) |
| 📝 Structured logging | ✅ done | [`app/core/logging.py`](app/core/logging.py) |
| 🏗️ Modular, production-oriented codebase | ✅ done | [`app/`](app/) package layout below |

---

## 5. Proposed project structure

```
vector-rag/
├── main.py                     # entrypoint: starts the FastAPI app
├── app/
│   ├── api/
│   │   ├── routes_chat.py      # POST /chat (streaming), GET /history
│   │   └── routes_upload.py    # POST /upload, GET /documents
│   ├── core/
│   │   ├── config.py           # settings (pydantic-settings, env vars)
│   │   └── logging.py          # structlog setup
│   ├── ingestion/
│   │   ├── loaders.py          # PDF/TXT -> raw text
│   │   ├── validators.py       # extension/MIME/size checks
│   │   ├── moderation.py       # content moderation pass
│   │   ├── language.py         # language detection
│   │   ├── cleaning.py         # text normalization
│   │   └── chunking.py         # splitter + overlap strategy
│   ├── embeddings/
│   │   └── embedder.py         # SentenceTransformer wrapper (batched)
│   ├── retrieval/
│   │   ├── vector_store.py     # ChromaDB client wrapper
│   │   ├── bm25_index.py       # BM25 index build/query
│   │   ├── hybrid.py           # RRF fusion of vector + BM25
│   │   ├── multi_query.py      # LLM query expansion
│   │   ├── mmr.py              # MMR diversification
│   │   └── reranker.py         # CrossEncoder rerank
│   ├── generation/
│   │   └── ollama_client.py    # prompt assembly + streaming generation
│   └── models/
│       └── schemas.py          # pydantic request/response models
├── static/                     # chat UI (HTML/CSS/JS)
├── data/                       # uploads + chroma persistence (gitignored)
├── tests/
├── pyproject.toml
└── README.md
```

---

## 6. Pipeline detail

### Ingestion (on upload)
1. **Validate** — extension whitelist, MIME sniff, max size, reject empty/corrupt files.
2. **Load** — extract raw text (PDF via `pypdf`, page-aware).
3. **Moderate** — screen extracted text before it's indexed.
4. **Detect language** — tag document/chunk metadata.
5. **Clean** — normalize whitespace, fix PDF hyphenation/ligatures, strip control chars.
6. **Chunk** — recursive splitter, target ~400-800 tokens with overlap.
7. **Embed** — batch-encode chunks with Sentence-Transformers.
8. **Index** — upsert vectors + metadata into ChromaDB; add tokenized chunks to the BM25 index.

### Retrieval (on chat message)
1. **Multi-query expansion** — ask the local LLM for 2-3 paraphrases of the user question.
2. **Hybrid search** — run vector search + BM25 per query variant, fuse via reciprocal rank fusion.
3. **MMR** — diversify the fused candidate set to avoid near-duplicate chunks.
4. **Rerank** — CrossEncoder scores (query, chunk) pairs; take top-k.
5. **Generate** — assemble a grounded prompt (top-k chunks + citations) and stream the Ollama response back over SSE.

---

## 7. Build roadmap

**Phase 1 — MVP (walking skeleton)** ✅ done
- FastAPI app + chat page.
- PDF/TXT upload → load → clean → chunk → embed → store in ChromaDB.
- Vector similarity search → stuff context into prompt → Ollama generation.

**Phase 2 — Retrieval quality** ✅ done
- BM25 index + hybrid fusion (RRF) — [`app/retrieval/bm25_index.py`](app/retrieval/bm25_index.py), [`app/retrieval/hybrid.py`](app/retrieval/hybrid.py)
- MMR diversification — [`app/retrieval/mmr.py`](app/retrieval/mmr.py)
- CrossEncoder reranking — [`app/retrieval/reranker.py`](app/retrieval/reranker.py)

**Phase 3 — Robustness & UX** ✅ done
- File validation, content moderation, language detection — [`app/ingestion/`](app/ingestion/)
- Streaming responses (SSE) in the chat UI, source-chunk citations in answers — [`app/api/routes_chat.py`](app/api/routes_chat.py), [`static/chat.js`](static/chat.js)
- Multi-query retrieval — [`app/retrieval/multi_query.py`](app/retrieval/multi_query.py)

**Phase 4 — Production polish** ✅ done
- Structured logging (structlog, JSON) — [`app/core/logging.py`](app/core/logging.py)
- Config via env vars / `.env` — [`app/core/config.py`](app/core/config.py)
- Basic test suite (chunking, cleaning, RRF fusion, MMR) — [`tests/`](tests/), run with `uv run pytest`
- `.txt` support alongside `.pdf` — both live in [`app/ingestion/loaders.py`](app/ingestion/loaders.py)

### Verified end-to-end
Uploaded a sample PDF, asked a question about its content through `/api/chat`, and confirmed: hybrid retrieval (vector + BM25) ran across multi-query variants, results were RRF-fused → MMR-diversified → CrossEncoder-reranked, and `gemma4:latest` streamed back a grounded, cited answer over SSE. `uv run pytest` — 13/13 passing.

### Not yet done (natural next steps, out of scope for this pass)
- No automated tests for the ingestion pipeline or API endpoints (only pure-logic units are covered).
- No delete confirmation / auth on `DELETE /api/documents/{id}` — fine for local single-user use, not for anything shared.
- Content moderation is a small local keyword heuristic, not a real classifier — treat it as a basic safety net, not a guarantee.
- No OCR for scanned/image-only PDFs.

---

## 8. Prerequisites

- Python >= 3.11
- [Ollama](https://ollama.com) installed and running locally, with these models already pulled (per `ollama list`):
  - `gemma4:latest` — chat/generation model (used for answers + multi-query expansion)
  - `embeddinggemma:latest` — available; noted below as an alternative embedding backend
  - `qwen2.5-coder:7b`, `deepseek-coder-v2:16b` — not used by this project currently
- ~2-3 GB free disk for local Sentence-Transformer + cross-encoder models (downloaded on first run, separate from Ollama's own models)

## 9. Configuration (env vars, see `app/core/config.py`)

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server address |
| `OLLAMA_MODEL` | `gemma4:latest` | chat generation model |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-Transformer model |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | CrossEncoder model |
| `CHROMA_DIR` | `./data/chroma` | persistent vector store location |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `600` / `100` | chunking strategy |
| `TOP_K` | `5` | chunks passed to the LLM after reranking |
| `MAX_UPLOAD_MB` | `25` | upload size cap |

---

## 10. Running

```bash
# 1. start Ollama (models already pulled: gemma4:latest, embeddinggemma:latest)
ollama serve

# 2. install deps
uv sync

# 3. run the app
uv run python main.py
# → open http://localhost:8000

# run tests
uv run pytest
```
