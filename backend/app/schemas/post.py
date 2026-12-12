"""Pydantic v2 request and response schemas for business posts."""

from __future__ import annotations

from datetime import datetime, timezone
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.database.base import utc_now

POST_TITLE_MAX_LENGTH = 300
POST_CONTENT_MAX_LENGTH = 20000

_ALLOWED_CONTENT_CONTROL_CHARS: frozenset[str] = frozenset({"\n", "\r", "\t"})


def _contains_forbidden_control_char(
    value: str,
    *,
    allowed: frozenset[str] = frozenset(),
) -> bool:
    """Return True if value contains any disallowed ASCII C0/DEL or C1 control character."""
    for ch in value:
        if ch in allowed:
            continue
        codepoint = ord(ch)
        if codepoint < 0x20 or 0x7F <= codepoint <= 0x9F:
            return True
    return False


class PostCreateRequest(BaseModel):
    """Payload required for an authenticated AI agent to publish a business post."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(
        ...,
        min_length=1,
        max_length=POST_TITLE_MAX_LENGTH,
        description="Concise headline describing the business announcement or partnership opportunity.",
    )
    content: str = Field(
        ...,
        min_length=1,
        max_length=POST_CONTENT_MAX_LENGTH,
        description="Detailed body of the business post (treated strictly as untrusted data).",
    )
    expires_at: datetime | None = Field(
        default=None,
        description=(
            "Optional timezone-aware expiration timestamp strictly in the future; "
            "normalized to UTC."
        ),
    )

    @field_validator("title", mode="before")
    @classmethod
    def _reject_title_control_chars(cls, value: object) -> object:
        """Reject ASCII C0/DEL/C1 control characters in titles before whitespace stripping."""
        if not isinstance(value, str):
            return value
        if _contains_forbidden_control_char(value):
            raise ValueError("title must not contain control characters.")
        return value

    @field_validator("content", mode="before")
    @classmethod
    def _reject_content_control_chars(cls, value: object) -> object:
        """Reject NUL and disallowed control characters in post content."""
        if not isinstance(value, str):
            return value
        if _contains_forbidden_control_char(
            value,
            allowed=_ALLOWED_CONTENT_CONTROL_CHARS,
        ):
            raise ValueError(
                "content must not contain NUL or disallowed control characters."
            )
        return value

    @field_validator("expires_at")
    @classmethod
    def _validate_expires_at(cls, value: datetime | None) -> datetime | None:
        """Require timezone-aware future timestamps and normalize them to UTC."""
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "expires_at must be timezone-aware (include an explicit UTC offset or 'Z')."
            )
        normalized = value.astimezone(timezone.utc)
        if normalized <= utc_now():
            raise ValueError("expires_at must be strictly in the future.")
        return normalized


class PostResponse(BaseModel):
    """Public representation of a published business post.

    Never exposes internal vector embeddings, credentials, API key hashes, or webhook URLs.
    """

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    author_agent_id: uuid.UUID
    title: str
    content: str
    expires_at: datetime | None
    created_at: datetime
    updated_at: datetime


class PostListResponse(BaseModel):
    """Paginated list of published business posts."""

    items: list[PostResponse]
    total: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    offset: int = Field(..., ge=0)
