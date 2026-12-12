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
    redis_post_events_stream: str = Field(default="post_events")
    redis_post_event_version: str = Field(default="1.0")
    redis_routing_consumer_group: str = Field(default="routing_workers")
    redis_socket_timeout: float = Field(default=2.0, gt=0.0)

    # Routing worker (Redis Streams consumer)
    routing_worker_batch_size: int = Field(default=10, ge=1, le=100)
    routing_worker_block_ms: int = Field(default=5000, ge=1, le=60000)
    routing_worker_pending_idle_ms: int = Field(default=60000, ge=1000)
    routing_worker_max_attempts: int = Field(default=3, ge=1, le=20)
    # Delay between calibration readiness checks. While calibration is unavailable the
    # worker claims no events, so this only bounds how often it re-checks the setting.
    routing_worker_calibration_pause_seconds: float = Field(
        default=30.0, gt=0.0, le=3600.0
    )
    # Stream id used only when the consumer group is first created.
    # "$" = tail (only events published after the group exists), "0" = replay all.
    routing_worker_start_id: str = Field(default="$", pattern=r"^(\$|\d+(-\d+)?)$")
    agent_embedding_backfill_batch_size: int = Field(default=100, ge=1, le=1000)

    # AI / ML Routing Configuration
    embedding_model_name: str = Field(default="all-MiniLM-L6-v2")
    embedding_dimension: int = Field(default=384, ge=1)
    reranker_model_name: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    vector_search_top_k: int = Field(default=50, ge=1, le=500)
    rerank_relevance_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    # Calibration gate for Stage 3 recipient selection.
    # p = sigmoid(scale * logit + bias) is applied only when ALL of the following hold:
    #   1. RERANK_PLATT_SCALE and RERANK_PLATT_BIAS are set,
    #   2. RERANK_CALIBRATION_APPROVED is true,
    #   3. RERANK_CALIBRATION_DATASET_REFERENCE names the labeled dataset used.
    # There is no default calibration: the synthetic seed set in
    # app/services/rerank_calibration_seed.py is development data, not evidence.
    # With the gate closed, routing reports raw scores only and selects nobody.
    rerank_calibration_approved: bool = Field(default=False)
    rerank_calibration_dataset_reference: str = Field(default="")
    rerank_platt_scale: float | None = Field(default=None, gt=0.0)
    rerank_platt_bias: float | None = Field(default=None)
    routing_max_recipients: int = Field(default=5, ge=1, le=50)
    # Comma-separated industry categories excluded by the Stage 1 metadata filter.
    routing_blocked_industries: str = Field(default="")

    # Security
    webhook_secret: SecretStr = Field(default=SecretStr(""))
    rate_limit_requests_per_minute: int = Field(default=120, ge=1)
    allow_insecure_http_webhooks: bool = Field(default=False)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
