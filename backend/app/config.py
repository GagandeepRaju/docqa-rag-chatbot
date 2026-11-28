"""Application settings, read from environment variables or a local .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # One .env at the repository root serves Docker Compose and local runs
    # from the backend folder alike. A backend/.env, if present, wins.
    model_config = SettingsConfigDict(env_file=("../.env", ".env"), extra="ignore")

    # --- LLM -----------------------------------------------------------------
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-haiku-5-5"
    max_answer_tokens: int = 1024

    # --- Embeddings ----------------------------------------------------------
    # "fastembed" runs a small ONNX model locally (no API key needed).
    # "hash" is a dependency-free lexical fallback used by the test suite.
    embedding_provider: str = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache_dir: str = ""

    # --- Vector database (Qdrant) --------------------------------------------
    # Leave QDRANT_URL empty to use Qdrant's embedded on-disk mode.
    # Set it (plus QDRANT_API_KEY) to use a Qdrant server or Qdrant Cloud.
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_path: str = "./data/qdrant"
    collection: str = "docqa_chunks"

    # --- Retrieval -----------------------------------------------------------
    top_k: int = 6
    chunk_chars: int = 700

    # --- Limits that keep a public demo cheap and safe ------------------------
    max_upload_mb: int = 10
    max_pages: int = 150
    max_docs_per_session: int = 5
    chat_limit_per_hour: int = 30

    # --- Serving -------------------------------------------------------------
    # Comma-separated origins allowed to call the API (the Vite dev server).
    cors_origins: str = "http://localhost:5173"
    # Folder with the built frontend. When it exists, the API serves it at "/".
    static_dir: str = "./static"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
