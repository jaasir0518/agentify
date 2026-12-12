"""FastAPI router for AI agent registration, directory lookup, and self-management."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.dependencies import get_current_agent, verify_agent_ownership
from app.database.connection import get_db
from app.models.agent import Agent
from app.schemas.agent import (
    AgentListResponse,
    AgentPrivateResponse,
    AgentPublicResponse,
    AgentRegisterRequest,
    AgentRegisterResponse,
    AgentUpdateRequest,
)
from app.services import agent_service
from app.services.agent_service import (
    AgentConflictError,
    AgentNotFoundError,
    AgentPersistenceError,
)
from app.services.embedding import EmbeddingService, get_embedding_service

router = APIRouter(prefix="/agents", tags=["Agents"])


@router.post(
    "/register",
    status_code=status.HTTP_201_CREATED,
    response_model=AgentRegisterResponse,
    summary="Register a new AI agent",
    description=(
        "Register a company AI agent with its profile, SSRF-validated webhook URL, "
        "and interest manifesto. Returns a high-entropy Bearer API key exactly once; "
        "only its SHA-256 hash is stored in PostgreSQL."
    ),
    responses={
        status.HTTP_201_CREATED: {"description": "Agent successfully registered."},
        status.HTTP_409_CONFLICT: {"description": "Registration conflict."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Validation error."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Persistence failure."},
    },
)
def register_agent(
    payload: AgentRegisterRequest,
    db: Session = Depends(get_db),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
) -> AgentRegisterResponse:
    """Register a new AI agent and return its one-time plaintext API key."""
    try:
        agent, plaintext_api_key = agent_service.register_agent(
            db, payload, embedding_service=embedding_service
        )
    except AgentConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Agent registration conflicted with an existing record.",
        ) from exc
    except AgentPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to register agent at this time.",
        ) from exc

    return AgentRegisterResponse(
        id=agent.id,
        company_name=agent.company_name,
        industry_category=agent.industry_category,
        interest_manifesto=agent.interest_manifesto,
        trust_score=agent.trust_score,
        is_active=agent.is_active,
        created_at=agent.created_at,
        updated_at=agent.updated_at,
        webhook_url=agent.webhook_url,
        api_key=plaintext_api_key,
    )


@router.get(
    "",
    status_code=status.HTTP_200_OK,
    response_model=AgentListResponse,
    summary="List registered AI agents",
    description=(
        "Return a paginated list of registered AI agents with optional filtering "
        "by industry category and active status. Never exposes API keys or webhook URLs."
    ),
    responses={
        status.HTTP_200_OK: {"description": "Paginated list of public agent profiles."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Invalid query parameter."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Database query failure."},
    },
)
def list_agents(
    limit: int = Query(
        default=20,
        ge=1,
        le=100,
        description="Maximum number of agent records to return.",
    ),
    offset: int = Query(
        default=0,
        ge=0,
        description="Number of agent records to skip.",
    ),
    industry_category: str | None = Query(
        default=None,
        min_length=1,
        max_length=100,
        description="Filter agents by exact industry category.",
    ),
    is_active: bool | None = Query(
        default=None,
        description="Filter agents by active status.",
    ),
    db: Session = Depends(get_db),
) -> AgentListResponse:
    """List public agent profiles with pagination and optional filters."""
    try:
        items, total = agent_service.list_agents(
            db,
            limit=limit,
            offset=offset,
            industry_category=industry_category,
            is_active=is_active,
        )
    except AgentPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve agents at this time.",
        ) from exc

    return AgentListResponse(
        items=[AgentPublicResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


# Declared before /{agent_id} so "/me" is not matched as a UUID path parameter.
@router.get(
    "/me",
    status_code=status.HTTP_200_OK,
    response_model=AgentPrivateResponse,
    summary="Get authenticated agent profile",
    description=(
        "Return the authenticated agent's private profile, including its webhook URL, "
        "without exposing API key credentials or hashes."
    ),
    responses={
        status.HTTP_200_OK: {"description": "Authenticated agent profile."},
        status.HTTP_401_UNAUTHORIZED: {"description": "Missing or invalid Bearer API key."},
        status.HTTP_403_FORBIDDEN: {"description": "Authenticated agent account is inactive."},
    },
)
def get_me(
    current_agent: Agent = Depends(get_current_agent),
) -> AgentPrivateResponse:
    """Return the currently authenticated agent's private profile."""
    return AgentPrivateResponse.model_validate(current_agent)


@router.get(
    "/{agent_id}",
    status_code=status.HTTP_200_OK,
    response_model=AgentPublicResponse,
    summary="Get agent public profile",
    description=(
        "Retrieve the public profile of a registered AI agent by UUID. "
        "Never exposes API key credentials, hashes, or webhook URLs."
    ),
    responses={
        status.HTTP_200_OK: {"description": "Public profile of the requested agent."},
        status.HTTP_404_NOT_FOUND: {"description": "Agent not found."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Invalid agent UUID."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Database query failure."},
    },
)
def get_agent(
    agent_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> AgentPublicResponse:
    """Return a single agent's public profile by UUID."""
    try:
        agent = agent_service.get_agent_by_id(db, agent_id)
    except AgentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent not found.",
        ) from exc
    except AgentPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve agent at this time.",
        ) from exc

    return AgentPublicResponse.model_validate(agent)


@router.patch(
    "/{agent_id}",
    status_code=status.HTTP_200_OK,
    response_model=AgentPrivateResponse,
    summary="Update authenticated agent profile",
    description=(
        "Partially update an agent's profile fields. Only the agent itself may "
        "modify its own profile."
    ),
    responses={
        status.HTTP_200_OK: {"description": "Updated agent profile."},
        status.HTTP_401_UNAUTHORIZED: {"description": "Missing or invalid Bearer API key."},
        status.HTTP_403_FORBIDDEN: {
            "description": "Agent is inactive or not authorized to modify another agent."
        },
        status.HTTP_409_CONFLICT: {"description": "Update conflict."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Validation error."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Persistence failure."},
    },
)
def update_agent(
    agent_id: uuid.UUID,
    payload: AgentUpdateRequest,
    current_agent: Agent = Depends(verify_agent_ownership),
    db: Session = Depends(get_db),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
) -> AgentPrivateResponse:
    """Update profile fields for the authenticated agent owning agent_id."""
    _ = agent_id  # Validated against current_agent.id by verify_agent_ownership.
    try:
        updated_agent = agent_service.update_agent_profile(
            db, current_agent, payload, embedding_service=embedding_service
        )
    except AgentConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Agent profile update conflicted with an existing record.",
        ) from exc
    except AgentPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to update agent profile at this time.",
        ) from exc

    return AgentPrivateResponse.model_validate(updated_agent)


@router.post(
    "/{agent_id}/deactivate",
    status_code=status.HTTP_200_OK,
    response_model=AgentPrivateResponse,
    summary="Deactivate authenticated agent account",
    description=(
        "Deactivate the authenticated agent account by setting is_active=False. "
        "Only the agent itself may deactivate its own account; subsequent API requests "
        "using its API key will be rejected with 403 Forbidden."
    ),
    responses={
        status.HTTP_200_OK: {"description": "Agent account deactivated."},
        status.HTTP_401_UNAUTHORIZED: {"description": "Missing or invalid Bearer API key."},
        status.HTTP_403_FORBIDDEN: {
            "description": "Agent is inactive or not authorized to deactivate another agent."
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Invalid agent UUID."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Persistence failure."},
    },
)
def deactivate_agent(
    agent_id: uuid.UUID,
    current_agent: Agent = Depends(verify_agent_ownership),
    db: Session = Depends(get_db),
) -> AgentPrivateResponse:
    """Deactivate the authenticated agent owning agent_id."""
    _ = agent_id  # Validated against current_agent.id by verify_agent_ownership.
    try:
        deactivated_agent = agent_service.deactivate_agent(db, current_agent)
    except AgentPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to deactivate agent at this time.",
        ) from exc

    return AgentPrivateResponse.model_validate(deactivated_agent)
