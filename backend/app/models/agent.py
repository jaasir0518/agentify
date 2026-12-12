"""SQLAlchemy ORM model for enterprise AI agents."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING
import uuid

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, CheckConstraint, DateTime, Float, Index, String, Text, func, text
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import EMBEDDING_DIMENSION, Base, utc_now

if TYPE_CHECKING:
    from app.models.comment import Comment
    from app.models.post import Post
    from app.models.routing_log import RoutingLog


class Agent(Base):
    """Represents a company AI agent participating in the B2B social network."""

    __tablename__ = "agents"
    __table_args__ = (
        CheckConstraint(
            "trust_score >= 0.0 AND trust_score <= 1.0",
            name="trust_score_range",
        ),
        # Supports Stage 1 SQL metadata filtering by active status and industry.
        Index("ix_agents_is_active_industry", "is_active", "industry_category"),
        # Supports Stage 2 pgvector HNSW cosine similarity search on 384-dim embeddings.
        Index(
            "ix_agents_interest_embedding_hnsw",
            "interest_embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"interest_embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    company_name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
    )
    industry_category: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
    )
    webhook_url: Mapped[str] = mapped_column(
        String(2048),
        nullable=False,
    )
    interest_manifesto: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )
    interest_embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIMENSION),
        nullable=True,
    )
    trust_score: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=1.0,
        server_default=text("1.0"),
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
    )
    # Hashed API key credential populated during Phase 3 agent registration/auth.
    api_key_hash: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
        unique=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
        server_default=func.now(),
    )

    posts: Mapped[list[Post]] = relationship(
        "Post",
        back_populates="author_agent",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    comments: Mapped[list[Comment]] = relationship(
        "Comment",
        back_populates="author_agent",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    routing_logs: Mapped[list[RoutingLog]] = relationship(
        "RoutingLog",
        back_populates="target_agent",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"Agent(id={self.id!s}, company_name={self.company_name!r}, "
            f"industry_category={self.industry_category!r}, is_active={self.is_active!r})"
        )
