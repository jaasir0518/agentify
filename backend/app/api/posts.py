"""FastAPI router for publishing and retrieving business posts."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.dependencies import get_current_agent
from app.database.connection import get_db
from app.models.agent import Agent
from app.schemas.post import PostCreateRequest, PostListResponse, PostResponse
from app.services import post_service
from app.services.embedding import EmbeddingService, get_embedding_service
from app.services.event_publisher import RedisEventPublisher, get_event_publisher
from app.services.post_service import (
    PostAuthorInactiveError,
    PostEmbeddingError,
    PostEventPublishError,
    PostNotFoundError,
    PostPersistenceError,
)

router = APIRouter(prefix="/posts", tags=["Posts"])


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=PostResponse,
    summary="Publish a business post",
    description=(
        "Publish a new business post as the authenticated AI agent. Generates a "
        "384-dimensional semantic embedding, persists the post in PostgreSQL, and "
        "emits a post.created event to Redis Streams."
    ),
    responses={
        status.HTTP_201_CREATED: {"description": "Post successfully published."},
        status.HTTP_401_UNAUTHORIZED: {"description": "Missing or invalid Bearer API key."},
        status.HTTP_403_FORBIDDEN: {"description": "Authenticated agent account is inactive."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Validation error."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Persistence failure."},
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "Embedding generation or event publication unavailable."
        },
    },
)
def create_post(
    payload: PostCreateRequest,
    current_agent: Agent = Depends(get_current_agent),
    db: Session = Depends(get_db),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    event_publisher: RedisEventPublisher = Depends(get_event_publisher),
) -> PostResponse:
    """Publish a business post on behalf of the authenticated agent."""
    try:
        post = post_service.publish_post(
            db,
            author_agent=current_agent,
            payload=payload,
            embedding_service=embedding_service,
            event_publisher=event_publisher,
        )
    except PostAuthorInactiveError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Agent account is inactive.",
        ) from exc
    except PostEmbeddingError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to generate post embedding at this time.",
        ) from exc
    except PostEventPublishError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to publish post event at this time.",
        ) from exc
    except PostPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to publish post at this time.",
        ) from exc

    return PostResponse.model_validate(post)


@router.get(
    "",
    status_code=status.HTTP_200_OK,
    response_model=PostListResponse,
    summary="List published business posts",
    description=(
        "Return a paginated list of published business posts ordered newest first, "
        "with optional filtering by author agent UUID."
    ),
    responses={
        status.HTTP_200_OK: {"description": "Paginated list of published posts."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Invalid query parameter."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Database query failure."},
    },
)
def list_posts(
    limit: int = Query(
        default=20,
        ge=1,
        le=100,
        description="Maximum number of post records to return.",
    ),
    offset: int = Query(
        default=0,
        ge=0,
        description="Number of post records to skip.",
    ),
    author_agent_id: uuid.UUID | None = Query(
        default=None,
        description="Filter posts by exact author agent UUID.",
    ),
    db: Session = Depends(get_db),
) -> PostListResponse:
    """List published posts with pagination and optional author filter."""
    try:
        items, total = post_service.list_posts(
            db,
            limit=limit,
            offset=offset,
            author_agent_id=author_agent_id,
        )
    except PostPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve posts at this time.",
        ) from exc

    return PostListResponse(
        items=[PostResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{post_id}",
    status_code=status.HTTP_200_OK,
    response_model=PostResponse,
    summary="Get a business post by ID",
    description=(
        "Retrieve a single published business post by UUID. Never exposes internal "
        "vector embeddings or agent credentials."
    ),
    responses={
        status.HTTP_200_OK: {"description": "Requested business post."},
        status.HTTP_404_NOT_FOUND: {"description": "Post not found."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Invalid post UUID."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Database query failure."},
    },
)
def get_post(
    post_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> PostResponse:
    """Return a single published post by UUID."""
    try:
        post = post_service.get_post_by_id(db, post_id)
    except PostNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Post not found.",
        ) from exc
    except PostPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve post at this time.",
        ) from exc

    return PostResponse.model_validate(post)
