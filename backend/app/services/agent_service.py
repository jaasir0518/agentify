"""Business logic for AI agent registration, retrieval, profile updates, and deactivation."""

from __future__ import annotations

import logging
import uuid

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.security import generate_api_key, hash_api_key
from app.database.base import utc_now
from app.models.agent import Agent
from app.schemas.agent import AgentRegisterRequest, AgentUpdateRequest
from app.services.agent_profile_service import safe_embed_interest_manifesto
from app.services.embedding import EmbeddingService

logger = logging.getLogger(__name__)

_UPDATABLE_PROFILE_FIELDS: frozenset[str] = frozenset(
    {
        "company_name",
        "industry_category",
        "webhook_url",
        "interest_manifesto",
    }
)


class AgentServiceError(Exception):
    """Base domain exception for agent service operations."""


class AgentNotFoundError(AgentServiceError):
    """Raised when a requested agent does not exist."""


class AgentConflictError(AgentServiceError):
    """Raised when an agent write violates a database uniqueness or integrity constraint."""


class AgentPersistenceError(AgentServiceError):
    """Raised when a database operation fails unexpectedly."""


def register_agent(
    db: Session,
    payload: AgentRegisterRequest,
    *,
    embedding_service: EmbeddingService | None = None,
) -> tuple[Agent, str]:
    """Create a new AI agent with a freshly generated, SHA-256 hashed API key.

    Returns the persisted Agent ORM instance alongside the one-time plaintext API key.
    Only the SHA-256 hash is stored in the database; credentials are never logged.

    When an embedding service is supplied, the interest manifesto is embedded for
    pgvector routing. Embedding is best-effort: a model failure leaves the column
    NULL so registration still succeeds and a backfill job can retry.
    """
    plaintext_api_key = generate_api_key()
    key_hash = hash_api_key(plaintext_api_key)

    interest_embedding = (
        safe_embed_interest_manifesto(embedding_service, payload.interest_manifesto)
        if embedding_service is not None
        else None
    )

    agent = Agent(
        company_name=payload.company_name,
        industry_category=payload.industry_category,
        webhook_url=payload.webhook_url,
        interest_manifesto=payload.interest_manifesto,
        interest_embedding=interest_embedding,
        trust_score=1.0,
        is_active=True,
        api_key_hash=key_hash,
    )

    try:
        db.add(agent)
        db.commit()
        db.refresh(agent)
    except IntegrityError as exc:
        db.rollback()
        # Log only exception class so database constraint detail cannot leak key hashes.
        logger.warning(
            "Agent registration failed due to integrity conflict: %s",
            exc.__class__.__name__,
        )
        raise AgentConflictError(
            "Agent registration conflicted with an existing record."
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Agent registration failed during persistence: %s",
            exc.__class__.__name__,
        )
        raise AgentPersistenceError("Failed to register agent.") from exc

    logger.info(
        "Registered agent id=%s industry_category=%s",
        agent.id,
        agent.industry_category,
    )
    return agent, plaintext_api_key


def get_agent_by_id(db: Session, agent_id: uuid.UUID) -> Agent:
    """Retrieve a single agent by UUID or raise AgentNotFoundError."""
    try:
        stmt = select(Agent).where(Agent.id == agent_id)
        agent = db.scalar(stmt)
    except SQLAlchemyError as exc:
        logger.error(
            "Failed to query agent id=%s: %s",
            agent_id,
            exc.__class__.__name__,
        )
        raise AgentPersistenceError("Failed to retrieve agent.") from exc

    if agent is None:
        raise AgentNotFoundError(f"Agent {agent_id} was not found.")

    return agent


def list_agents(
    db: Session,
    *,
    limit: int = 20,
    offset: int = 0,
    industry_category: str | None = None,
    is_active: bool | None = None,
) -> tuple[list[Agent], int]:
    """Return a paginated, deterministically ordered list of agents and total count."""
    filters = []
    if industry_category is not None:
        filters.append(Agent.industry_category == industry_category.strip())
    if is_active is not None:
        filters.append(Agent.is_active == is_active)

    count_stmt = select(func.count()).select_from(Agent)
    items_stmt = (
        select(Agent)
        .order_by(Agent.created_at.desc(), Agent.id.desc())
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
        logger.error("Failed to list agents: %s", exc.__class__.__name__)
        raise AgentPersistenceError("Failed to list agents.") from exc

    return items, total


def update_agent_profile(
    db: Session,
    agent: Agent,
    payload: AgentUpdateRequest,
    *,
    embedding_service: EmbeddingService | None = None,
) -> Agent:
    """Apply validated partial profile updates to an existing agent."""
    update_data = payload.model_dump(exclude_unset=True)
    updated_fields: list[str] = []

    for field_name, value in update_data.items():
        if field_name in _UPDATABLE_PROFILE_FIELDS and value is not None:
            setattr(agent, field_name, value)
            updated_fields.append(field_name)

    # A changed manifesto invalidates the routing embedding; regenerate it.
    if embedding_service is not None and "interest_manifesto" in update_data:
        new_manifesto = update_data["interest_manifesto"]
        if isinstance(new_manifesto, str):
            new_embedding = safe_embed_interest_manifesto(
                embedding_service, new_manifesto
            )
            if new_embedding is not None:
                agent.interest_embedding = new_embedding

    agent.updated_at = utc_now()

    try:
        db.commit()
        db.refresh(agent)
    except IntegrityError as exc:
        db.rollback()
        logger.warning(
            "Agent profile update failed due to integrity conflict for id=%s: %s",
            agent.id,
            exc.__class__.__name__,
        )
        raise AgentConflictError(
            "Agent profile update conflicted with an existing record."
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Agent profile update failed for id=%s: %s",
            agent.id,
            exc.__class__.__name__,
        )
        raise AgentPersistenceError("Failed to update agent profile.") from exc

    logger.info(
        "Updated agent profile id=%s fields=%s",
        agent.id,
        sorted(updated_fields),
    )
    return agent


def deactivate_agent(db: Session, agent: Agent) -> Agent:
    """Deactivate an agent account so it can no longer authenticate or receive routes."""
    agent.is_active = False
    agent.updated_at = utc_now()

    try:
        db.commit()
        db.refresh(agent)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Agent deactivation failed for id=%s: %s",
            agent.id,
            exc.__class__.__name__,
        )
        raise AgentPersistenceError("Failed to deactivate agent.") from exc

    logger.info("Deactivated agent id=%s", agent.id)
    return agent
