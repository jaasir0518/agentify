"""Database (PostgreSQL + pgvector) and Redis connectivity helpers."""

from collections.abc import Generator
import logging
from typing import Any

from redis import Redis
from redis.exceptions import RedisError
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings

logger = logging.getLogger(__name__)

settings = get_settings()

_connect_args: dict[str, Any] = (
    {"connect_timeout": 3} if settings.database_url.startswith("postgresql") else {}
)

engine = create_engine(
    settings.database_url,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    pool_pre_ping=True,
    echo=settings.db_echo,
    connect_args=_connect_args,
)

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
    class_=Session,
)


def get_db() -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy session for FastAPI route dependencies."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_pgvector_extension() -> bool:
    """Ensure the pgvector extension is enabled in PostgreSQL.

    Returns True if enabled successfully, or False if the database is unreachable
    or the extension cannot be created.
    """
    try:
        with engine.begin() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        return True
    except SQLAlchemyError as exc:
        logger.warning("Failed to initialize pgvector extension: %s", exc.__class__.__name__)
        return False


def check_database_health() -> dict[str, Any]:
    """Verify live PostgreSQL connectivity and pgvector cosine distance functionality."""
    try:
        with engine.connect() as connection:
            pg_version = connection.execute(text("SHOW server_version")).scalar_one()
            ext_version = connection.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ).scalar_one_or_none()

            pgvector_operational = False
            if ext_version is not None:
                # Verify the cosine distance operator (<=>) works on vector values.
                distance = connection.execute(
                    text("SELECT ('[1,0,0]'::vector <=> '[1,0,0]'::vector)")
                ).scalar_one()
                pgvector_operational = float(distance) == 0.0

            return {
                "connected": True,
                "postgresql_version": str(pg_version),
                "pgvector_installed": ext_version is not None,
                "pgvector_version": str(ext_version) if ext_version is not None else None,
                "pgvector_operational": pgvector_operational,
            }
    except SQLAlchemyError as exc:
        logger.error("PostgreSQL health check failed: %s", exc.__class__.__name__)
        return {
            "connected": False,
            "postgresql_version": None,
            "pgvector_installed": False,
            "pgvector_version": None,
            "pgvector_operational": False,
            "error": exc.__class__.__name__,
        }


def check_redis_health() -> dict[str, Any]:
    """Verify live Redis connectivity for Redis Streams background processing."""
    client: Redis | None = None
    try:
        client = Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=2,
            socket_timeout=2,
            decode_responses=True,
        )
        pong = bool(client.ping())
        return {
            "connected": pong,
        }
    except RedisError as exc:
        logger.error("Redis health check failed: %s", exc.__class__.__name__)
        return {
            "connected": False,
            "error": exc.__class__.__name__,
        }
    finally:
        if client is not None:
            client.close()
