"""Application configuration loaded securely from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
ENV_FILE_PATH = BACKEND_DIR / ".env"


class Settings(BaseSettings):
    """Typed runtime settings for the AI Agent Social Network backend."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="AI Agent Social Network")
    app_version: str = Field(default="0.1.0")
    app_env: str = Field(default="development")
    debug: bool = Field(default=False)
    api_v1_prefix: str = Field(default="/api/v1")

    # Database (PostgreSQL 16 + pgvector)
    database_url: str = Field(
        default="postgresql+psycopg://agent_net_user:agent_net_local_dev_password@localhost:5432/ai_agent_network"
    )
    db_pool_size: int = Field(default=10, ge=1, le=100)
    db_max_overflow: int = Field(default=20, ge=0, le=100)
    db_echo: bool = Field(default=False)

    # Redis (Redis Streams)
    redis_url: str = Field(default="redis://localhost:6379/0")
    redis_notification_stream: str = Field(default="agent_notifications")
    redis_consumer_group: str = Field(default="notification_workers")

    # AI / ML Routing Configuration
    embedding_model_name: str = Field(default="all-MiniLM-L6-v2")
    embedding_dimension: int = Field(default=384, ge=1)
    reranker_model_name: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    vector_search_top_k: int = Field(default=50, ge=1, le=500)
    rerank_relevance_threshold: float = Field(default=0.75, ge=0.0, le=1.0)

    # Security
    webhook_secret: SecretStr = Field(default=SecretStr(""))
    rate_limit_requests_per_minute: int = Field(default=120, ge=1)
    allow_insecure_http_webhooks: bool = Field(default=False)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
