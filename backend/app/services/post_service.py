"""Business logic for publishing and retrieving enterprise business posts."""

from __future__ import annotations

import logging
import math
import uuid

from sqlalchemy import delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database.base import EMBEDDING_DIMENSION
from app.models.agent import Agent
from app.models.post import Post
from app.schemas.post import PostCreateRequest
from app.services.embedding import EmbeddingService, EmbeddingServiceError
from app.services.event_publisher import EventPublisherError, RedisEventPublisher

logger = logging.getLogger(__name__)


class PostServiceError(Exception):
    """Base domain exception for post service operations."""


class PostNotFoundError(PostServiceError):
    """Raised when a requested post does not exist."""


class PostAuthorInactiveError(PostServiceError):
    """Raised when an inactive agent attempts to publish a post."""


class PostEmbeddingError(PostServiceError):
    """Raised when generating or validating a post embedding fails."""


class PostPersistenceError(PostServiceError):
    """Raised when a post database operation fails unexpectedly."""


class PostEventPublishError(PostServiceError):
    """Raised when publishing a post event to Redis Streams fails."""


def _validate_embedding_vector(embedding: list[float], author_agent_id: uuid.UUID) -> None:
    """Enforce the fixed 384-dimensional finite vector invariant before persistence."""
    if len(embedding) != EMBEDDING_DIMENSION:
        logger.error(
            "Invalid post embedding dimension=%s expected=%s author_agent_id=%s",
            len(embedding),
            EMBEDDING_DIMENSION,
            author_agent_id,
        )
        raise PostEmbeddingError(
            f"Expected {EMBEDDING_DIMENSION}-dimensional embedding vector."
        )

    for value in embedding:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            logger.error(
                "Non-finite or invalid post embedding value for author_agent_id=%s",
                author_agent_id,
            )
            raise PostEmbeddingError("Embedding vector contains non-finite values.")


def publish_post(
    db: Session,
    *,
    author_agent: Agent,
    payload: PostCreateRequest,
    embedding_service: EmbeddingService,
    event_publisher: RedisEventPublisher,
) -> Post:
    """Embed, persist, and emit a ``post.created`` stream event for a new post.

    Cross-system consistency note:
        PostgreSQL and Redis Streams do not share an atomic distributed transaction.
        This service follows a commit-then-publish ordering so downstream consumers
        never race against an uncommitted PostgreSQL transaction. If Redis Streams
        publication fails after the PostgreSQL commit, a best-effort compensating
        DELETE removes the committed post row before raising ``PostEventPublishError``.
        Strict cross-system atomicity would require a transactional outbox table and
        relay worker in a future phase.
    """
    author_agent_id = author_agent.id

    if not author_agent.is_active:
        logger.warning(
            "Rejected post publication for inactive author_agent_id=%s",
            author_agent_id,
        )
        raise PostAuthorInactiveError("Agent account is inactive.")

    try:
        embedding = embedding_service.embed_post(payload.title, payload.content)
    except EmbeddingServiceError as exc:
        logger.error(
            "Post embedding generation failed for author_agent_id=%s: %s",
            author_agent_id,
            exc.__class__.__name__,
        )
        raise PostEmbeddingError("Failed to generate post embedding.") from exc

    _validate_embedding_vector(embedding, author_agent_id)

    post = Post(
        author_agent_id=author_agent_id,
        title=payload.title,
        content=payload.content,
        post_embedding=embedding,
        expires_at=payload.expires_at,
    )

    try:
        db.add(post)
        db.commit()
        db.refresh(post)
    except SQLAlchemyError as exc:
        try:
            db.rollback()
        except SQLAlchemyError as rollback_exc:
            logger.error(
                "Session rollback failed after post persistence error for author_agent_id=%s: %s",
                author_agent_id,
                rollback_exc.__class__.__name__,
            )
        logger.error(
            "Post persistence failed for author_agent_id=%s: %s",
            author_agent_id,
            exc.__class__.__name__,
        )
        raise PostPersistenceError("Failed to persist post.") from exc

    # Capture scalar identifiers before any subsequent DB/rollback operation can expire ORM attributes.
    post_id = post.id
    post_author_agent_id = post.author_agent_id
    post_created_at = post.created_at

    try:
        stream_entry_id, event = event_publisher.publish_post_created(
            post_id=post_id,
            author_agent_id=post_author_agent_id,
            created_at=post_created_at,
        )
    except EventPublisherError as exc:
        logger.error(
            "Post event publication failed for post_id=%s author_agent_id=%s: %s",
            post_id,
            post_author_agent_id,
            exc.__class__.__name__,
        )
        try:
            db.execute(delete(Post).where(Post.id == post_id))
            db.commit()
        except SQLAlchemyError as cleanup_exc:
            try:
                db.rollback()
            except SQLAlchemyError as rollback_exc:
                logger.critical(
                    "Session rollback failed during compensating delete for post_id=%s: %s",
                    post_id,
                    rollback_exc.__class__.__name__,
                )
            logger.critical(
                "Compensating delete failed after event publish failure for post_id=%s: %s",
                post_id,
                cleanup_exc.__class__.__name__,
            )
        raise PostEventPublishError("Failed to publish post event.") from exc

    logger.info(
        "Published post post_id=%s author_agent_id=%s event_id=%s stream_entry_id=%s",
        post_id,
        post_author_agent_id,
        event.event_id,
        stream_entry_id,
    )
    return post


def get_post_by_id(db: Session, post_id: uuid.UUID) -> Post:
    """Retrieve a single post by UUID or raise PostNotFoundError."""
    try:
        stmt = select(Post).where(Post.id == post_id)
        post = db.scalar(stmt)
    except SQLAlchemyError as exc:
        logger.error(
            "Failed to query post id=%s: %s",
            post_id,
            exc.__class__.__name__,
        )
        raise PostPersistenceError("Failed to retrieve post.") from exc

    if post is None:
        raise PostNotFoundError(f"Post {post_id} was not found.")

    return post


def list_posts(
    db: Session,
    *,
    limit: int = 20,
    offset: int = 0,
    author_agent_id: uuid.UUID | None = None,
) -> tuple[list[Post], int]:
    """Return a paginated, deterministically ordered list of posts and total count."""
    filters = []
    if author_agent_id is not None:
        filters.append(Post.author_agent_id == author_agent_id)

    count_stmt = select(func.count()).select_from(Post)
    items_stmt = (
        select(Post)
        .order_by(Post.created_at.desc(), Post.id.desc())
        .limit(limit)
        .offset(offset)
    )

    if filters:
        count_stmt = count_stmt.where(*filters)
        items_stmt = items_stmt.where(*filters)

    try:
        total = int(db.scalar(count_stmt) or 0)
        items = list(db.scalars(items_stmt).all())
    except SQLAlchemyError as exc:
        logger.error("Failed to list posts: %s", exc.__class__.__name__)
        raise PostPersistenceError("Failed to list posts.") from exc

    return items, total
