"""Generation and persistence of agent interest embeddings.

The agent ``interest_manifesto`` is the text that represents the agent in pgvector
routing. It is embedded once with the same 384-dimensional
``sentence-transformers/all-MiniLM-L6-v2`` model used for posts, so both columns stay
in the same normalized cosine space.

Handling of missing embeddings:
    Registration and profile updates generate the embedding on a best-effort basis so
    a model failure never blocks agent onboarding. Agents without an embedding are
    excluded by the Stage 1 routing filter until
    :func:`backfill_missing_interest_embeddings` (or
    ``python -m app.workers.backfill_agent_embeddings``) fills them in.
"""

from __future__ import annotations

import logging
import math

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database.base import EMBEDDING_DIMENSION, utc_now
from app.models.agent import Agent
from app.services.embedding import EmbeddingService, EmbeddingServiceError

logger = logging.getLogger(__name__)


class AgentProfileServiceError(Exception):
    """Base domain exception for agent profile embedding operations."""


class AgentInterestEmbeddingError(AgentProfileServiceError):
    """Raised when an agent interest embedding cannot be generated or validated."""


class AgentProfilePersistenceError(AgentProfileServiceError):
    """Raised when an agent interest embedding cannot be persisted."""


def build_interest_embedding_text(manifesto: str) -> str:
    """Return validated, stripped manifesto text for embedding.

    The manifesto is untrusted data; it is never concatenated with instructions.
    """
    if not isinstance(manifesto, str) or not manifesto.strip():
        raise AgentInterestEmbeddingError(
            "Agent interest manifesto must be a non-empty string."
        )
    return manifesto.strip()


def _validate_interest_embedding(embedding: list[float]) -> list[float]:
    """Enforce the fixed 384-dimensional, finite, non-zero vector contract."""
    if not isinstance(embedding, list):
        raise AgentInterestEmbeddingError("Agent interest embedding must be a list.")
    if len(embedding) != EMBEDDING_DIMENSION:
        raise AgentInterestEmbeddingError(
            f"Expected {EMBEDDING_DIMENSION}-dimensional agent embedding."
        )
    values: list[float] = []
    for value in embedding:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise AgentInterestEmbeddingError(
                "Agent interest embedding contains non-finite values."
            )
        values.append(float(value))
    if math.hypot(*values) <= 0.0:
        raise AgentInterestEmbeddingError(
            "Agent interest embedding must have a positive L2 norm."
        )
    return values


def safe_embed_interest_manifesto(
    embedding_service: EmbeddingService,
    manifesto: str,
) -> list[float] | None:
    """Best-effort embedding used by registration and profile updates.

    Returns ``None`` (and logs without the manifesto text) when embedding fails, so
    onboarding continues and the backfill job can retry later.
    """
    try:
        text = build_interest_embedding_text(manifesto)
        return _validate_interest_embedding(embedding_service.embed_text(text))
    except (AgentProfileServiceError, EmbeddingServiceError) as exc:
        logger.warning(
            "Agent interest embedding skipped: %s", exc.__class__.__name__
        )
        return None


def embed_agent_interest(
    db: Session,
    agent: Agent,
    embedding_service: EmbeddingService,
    *,
    commit: bool = True,
) -> Agent:
    """Generate, validate, and persist an agent's 384-dim interest embedding."""
    agent_id = agent.id
    try:
        text = build_interest_embedding_text(agent.interest_manifesto)
        embedding = _validate_interest_embedding(embedding_service.embed_text(text))
    except (AgentProfileServiceError, EmbeddingServiceError) as exc:
        logger.error(
            "Agent interest embedding failed agent_id=%s: %s",
            agent_id,
            exc.__class__.__name__,
        )
        raise AgentInterestEmbeddingError(
            "Failed to generate agent interest embedding."
        ) from exc

    agent.interest_embedding = embedding
    agent.updated_at = utc_now()

    if commit:
        try:
            db.commit()
            db.refresh(agent)
        except SQLAlchemyError as exc:
            db.rollback()
            logger.error(
                "Agent interest embedding persistence failed agent_id=%s: %s",
                agent_id,
                exc.__class__.__name__,
            )
            raise AgentProfilePersistenceError(
                "Failed to persist agent interest embedding."
            ) from exc

    logger.info("Generated agent interest embedding agent_id=%s", agent_id)
    return agent


def backfill_missing_interest_embeddings(
    db: Session,
    embedding_service: EmbeddingService,
    *,
    limit: int = 100,
) -> int:
    """Embed agents that have no interest embedding and return the updated count.

    Only agents with a non-empty manifesto are selected. A failure for one agent is
    logged and skipped so the rest of the batch still proceeds.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise AgentProfileServiceError("limit must be a positive integer.")

    stmt = (
        select(Agent)
        .where(
            Agent.interest_embedding.is_(None),
            Agent.interest_manifesto.is_not(None),
            Agent.interest_manifesto != "",
        )
        .order_by(Agent.created_at.asc(), Agent.id.asc())
        .limit(limit)
    )

    try:
        agents = list(db.scalars(stmt).all())
    except SQLAlchemyError as exc:
        logger.error(
            "Agent embedding backfill query failed: %s", exc.__class__.__name__
        )
        raise AgentProfilePersistenceError(
            "Failed to retrieve agents for embedding backfill."
        ) from exc

    updated = 0
    for agent in agents:
        try:
            embed_agent_interest(db, agent, embedding_service, commit=False)
        except AgentProfileServiceError:
            continue
        updated += 1

    if updated:
        try:
            db.commit()
        except SQLAlchemyError as exc:
            db.rollback()
            logger.error(
                "Agent embedding backfill commit failed: %s", exc.__class__.__name__
            )
            raise AgentProfilePersistenceError(
                "Failed to persist agent embedding backfill."
            ) from exc

    logger.info(
        "Agent embedding backfill scanned=%s updated=%s", len(agents), updated
    )
    return updated
