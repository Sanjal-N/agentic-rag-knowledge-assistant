"""Application configuration via environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Agentic RAG Knowledge Assistant"
    app_version: str = "1.0.0"

    # Database
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/rag_db"

    # LLM Provider Configuration
    llm_provider: Literal["auto", "gemini", "openai"] = "auto"
    google_api_key: str = ""
    openai_api_key: str = ""

    gemini_chat_model: str = "gemini-2.0-flash"
    gemini_embedding_model: str = "text-embedding-004"
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # RAG Pipeline Parameters
    embedding_dim: int = 768
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retrieval_top_k: int = 10
    rerank_top_k: int = 5
    rrf_k: int = 60

    @field_validator("database_url", mode="before")
    @classmethod
    def normalize_database_url(cls, value: str) -> str:
        """Convert Render/Railway postgres:// URLs to SQLAlchemy psycopg3 dialect."""
        if not isinstance(value, str):
            return value
        if value.startswith("postgres://"):
            return value.replace("postgres://", "postgresql+psycopg://", 1)
        if value.startswith("postgresql://") and "+psycopg" not in value:
            return value.replace("postgresql://", "postgresql+psycopg://", 1)
        return value

    def resolve_provider(self) -> str:
        """Resolve which LLM provider is active based on config and available keys."""
        if self.llm_provider == "gemini":
            if not self.google_api_key:
                raise RuntimeError(
                    "LLM_PROVIDER is set to 'gemini' but GOOGLE_API_KEY is not configured."
                )
            return "gemini"
        if self.llm_provider == "openai":
            if not self.openai_api_key:
                raise RuntimeError(
                    "LLM_PROVIDER is set to 'openai' but OPENAI_API_KEY is not configured."
                )
            return "openai"

        # Auto-detect
        if self.google_api_key:
            return "gemini"
        if self.openai_api_key:
            return "openai"
        return "unconfigured"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
