"""FastAPI authentication and authorization dependencies for agent endpoints."""

from __future__ import annotations

import hmac
import logging
import uuid

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import (
    _DUMMY_API_KEY_HASH,
    hash_api_key,
    is_valid_api_key_format,
    verify_api_key_hash,
)
from app.database.connection import get_db
from app.models.agent import Agent

logger = logging.getLogger(__name__)

bearer_scheme = HTTPBearer(auto_error=False)

_DUMMY_API_KEY_HASH_BYTES: bytes = _DUMMY_API_KEY_HASH.encode("utf-8")


def _unauthorized_error(detail: str) -> HTTPException:
    """Build a 401 Unauthorized exception with the required WWW-Authenticate header."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_agent(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
    db: Session = Depends(get_db),
) -> Agent:
    """Authenticate an agent via an ``Authorization: Bearer <api_key>`` header.

    Looks up the agent by the SHA-256 hash of the presented API key, verifies the
    digest in constant time using ``hmac.compare_digest``, and rejects inactive
    accounts with HTTP 403. Plaintext API keys and hashes are never logged.
    """
    raw_authorization = request.headers.get("authorization")
    if not raw_authorization:
        raise _unauthorized_error("Missing Authorization header.")

    parts = raw_authorization.split(" ")
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
        raise _unauthorized_error("Malformed Authorization header. Expected 'Bearer <api_key>'.")

    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or credentials.credentials != parts[1]
    ):
        raise _unauthorized_error("Malformed Authorization header. Expected 'Bearer <api_key>'.")

    token = parts[1]
    if not is_valid_api_key_format(token):
        hmac.compare_digest(_DUMMY_API_KEY_HASH_BYTES, _DUMMY_API_KEY_HASH_BYTES)
        raise _unauthorized_error("Invalid API key.")

    computed_hash = hash_api_key(token)
    stmt = select(Agent).where(Agent.api_key_hash == computed_hash)
    agent = db.execute(stmt).scalar_one_or_none()

    if agent is None or not agent.api_key_hash:
        # Execute a constant-time dummy comparison when no matching record exists.
        hmac.compare_digest(_DUMMY_API_KEY_HASH_BYTES, computed_hash.encode("utf-8"))
        raise _unauthorized_error("Invalid API key.")

    if not verify_api_key_hash(token, agent.api_key_hash):
        raise _unauthorized_error("Invalid API key.")

    if not agent.is_active:
        logger.warning("Rejected authentication for inactive agent_id=%s", agent.id)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Agent account is inactive.",
        )

    return agent


def verify_agent_ownership(
    agent_id: uuid.UUID,
    current_agent: Agent = Depends(get_current_agent),
) -> Agent:
    """Ensure the authenticated agent is only acting on its own resource."""
    if current_agent.id != agent_id:
        logger.warning(
            "Authorization denied: agent_id=%s attempted to act on target_agent_id=%s",
            current_agent.id,
            agent_id,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to act on behalf of another agent.",
        )
    return current_agent
