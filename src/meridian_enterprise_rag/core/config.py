from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Meridian Enterprise RAG"
    app_version: str = "1.0.0"
    environment: str = "development"

    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    llm_api_key: str | None = None
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_max_tokens: int = 1024
    llm_timeout_seconds: float = 25.0
    api_auth_token: str | None = None
    rate_limit_per_minute: int = 60

    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    embedding_api_key: str | None = None
    embedding_base_url: str | None = None
    embedding_timeout_seconds: float = 30.0
    auto_ingest_on_startup: bool = False

    source_documents_dir: Path = Path("dataset/raw")

    evaluation_dataset_path: Path = Path("dataset/raw/rag_evaluation_dataset.json")

    chroma_persist_dir: Path = Path("storage/chroma")
    chroma_host: str | None = None
    chroma_port: int = 8001
    chroma_collection_name: str = "meridian_enterprise_knowledge"

    audit_log_max_bytes: int = 10_000_000
    audit_log_backup_count: int = 5

    retrieval_top_k: int = 5
    query_rewriting_enabled: bool = False
    query_rewriting_timeout_seconds: float = 15.0


settings = Settings()

