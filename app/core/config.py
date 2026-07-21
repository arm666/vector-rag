from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Ollama
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "gemma4:latest"

    # Embeddings / reranking
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Storage
    data_dir: Path = Path("./data")
    chroma_dir: Path = Path("./data/chroma")
    bm25_index_path: Path = Path("./data/bm25_index.pkl")
    upload_dir: Path = Path("./data/uploads")

    # Chunking
    chunk_size: int = 600
    chunk_overlap: int = 100

    # Retrieval
    top_k: int = 5
    candidate_k: int = 20
    mmr_k: int = 10
    mmr_lambda: float = 0.5
    multi_query_count: int = 3

    # Uploads
    max_upload_mb: int = 25
    allowed_extensions: tuple[str, ...] = (".pdf", ".txt")

    # Logging
    log_level: str = "INFO"
    log_json: bool = True

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
