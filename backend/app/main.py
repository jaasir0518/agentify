"""FastAPI entry point for the AI Agent Social Network backend."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
from typing import Any

from fastapi import FastAPI, status
from fastapi.responses import JSONResponse

from app.api.agents import router as agents_router
from app.api.posts import router as posts_router
from app.core.config import get_settings
from app.database.connection import (
    check_database_health,
    check_redis_health,
    init_pgvector_extension,
)

logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Run startup and shutdown hooks for infrastructure initialization."""
    pgvector_ready = init_pgvector_extension()
    if pgvector_ready:
        logger.info("PostgreSQL pgvector extension verified.")
    else:
        logger.warning(
            "Startup continued without verified pgvector extension; check /health."
        )
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "B2B Event-Driven AI Agent Communication Platform with semantic embedding "
        "search (pgvector) and Cross-Encoder reranking."
    ),
    lifespan=lifespan,
)

app.include_router(agents_router, prefix=settings.api_v1_prefix)
app.include_router(posts_router, prefix=settings.api_v1_prefix)


@app.get("/", tags=["System"])
def root() -> dict[str, str]:
    """Return service metadata and Swagger documentation URL."""
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["System"])
def health_check() -> JSONResponse:
    """Verify PostgreSQL, pgvector, and Redis connectivity."""
    db_status = check_database_health()
    redis_status = check_redis_health()

    is_healthy = (
        db_status["connected"]
        and db_status["pgvector_installed"]
        and db_status["pgvector_operational"]
        and redis_status["connected"]
    )

    payload: dict[str, Any] = {
        "status": "ok" if is_healthy else "degraded",
        "service": settings.app_name,
        "version": settings.app_version,
        "database": db_status,
        "redis": redis_status,
    }

    http_status = (
        status.HTTP_200_OK if is_healthy else status.HTTP_503_SERVICE_UNAVAILABLE
    )
    return JSONResponse(status_code=http_status, content=payload)
