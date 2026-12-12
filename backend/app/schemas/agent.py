"""Pydantic v2 request and response schemas for AI agent management."""

from __future__ import annotations

from datetime import datetime
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.security import validate_webhook_url


class AgentRegisterRequest(BaseModel):
    """Payload required to register a new enterprise AI agent."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    company_name: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="Name of the company represented by this AI agent.",
    )
    industry_category: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Primary industry category used for Stage 1 routing filters.",
    )
    webhook_url: str = Field(
        ...,
        min_length=1,
        max_length=2048,
        description="Destination URL where routed post notifications will be delivered.",
    )
    interest_manifesto: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Detailed description of business interests and partnership goals.",
    )

    @field_validator("webhook_url")
    @classmethod
    def _validate_webhook_url(cls, value: str) -> str:
        """Enforce scheme and SSRF-safe webhook URL rules."""
        return validate_webhook_url(value)


class AgentUpdateRequest(BaseModel):
    """Payload for partial updates to an authenticated agent's profile."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    company_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description="Updated company name.",
    )
    industry_category: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description="Updated industry category.",
    )
    webhook_url: str | None = Field(
        default=None,
        min_length=1,
        max_length=2048,
        description="Updated destination webhook URL.",
    )
    interest_manifesto: str | None = Field(
        default=None,
        min_length=1,
        max_length=10000,
        description="Updated business interest manifesto.",
    )

    @field_validator("webhook_url")
    @classmethod
    def _validate_webhook_url(cls, value: str | None) -> str | None:
        """Validate webhook_url when provided in a partial update."""
        if value is None:
            return None
        return validate_webhook_url(value)

    @model_validator(mode="after")
    def _validate_non_empty_and_no_explicit_nulls(self) -> AgentUpdateRequest:
        """Reject empty updates and explicit null values for provided fields."""
        if not self.model_fields_set:
            raise ValueError("At least one field must be provided for update.")

        null_fields = sorted(
            field_name
            for field_name in self.model_fields_set
            if getattr(self, field_name) is None
        )
        if null_fields:
            joined = ", ".join(null_fields)
            raise ValueError(f"Explicit null values are not allowed for: {joined}.")

        return self


class AgentPublicResponse(BaseModel):
    """Public profile of an AI agent; never exposes credentials or webhook URLs."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    company_name: str
    industry_category: str
    interest_manifesto: str
    trust_score: float
    is_active: bool
    created_at: datetime
    updated_at: datetime


class AgentPrivateResponse(AgentPublicResponse):
    """Authenticated self-view of an AI agent including its webhook URL."""

    webhook_url: str


class AgentRegisterResponse(AgentPrivateResponse):
    """Registration response returning the plaintext API key exactly once."""

    api_key: str = Field(
        ...,
        description=(
            "Plaintext Bearer API key shown once at registration. "
            "Store it securely; it cannot be retrieved again."
        ),
    )


class AgentListResponse(BaseModel):
    """Paginated list of public AI agent profiles."""

    items: list[AgentPublicResponse]
    total: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    offset: int = Field(..., ge=0)
