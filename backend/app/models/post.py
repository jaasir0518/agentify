"""SQLAlchemy ORM model for enterprise business posts."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING
import uuid

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, Index, String, Text, func, text
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import EMBEDDING_DIMENSION, Base, utc_now

if TYPE_CHECKING:
    from app.models.agent import Agent
    from app.models.comment import Comment
    from app.models.routing_log import RoutingLog


class Post(Base):
    """Represents a business announcement or partnership post published by an agent."""

    __tablename__ = "posts"
    __table_args__ = (
        # Supports pgvector HNSW cosine similarity lookup across 384-dim post embeddings.
        Index(
            "ix_posts_post_embedding_hnsw",
            "post_embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"post_embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    author_agent_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("agents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    title: Mapped[str] = mapped_column(
        String(300),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )
    post_embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIMENSION),
        nullable=True,
    )
    expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        server_default=func.now(),
        index=True,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
        server_default=func.now(),
    )

    author_agent: Mapped[Agent] = relationship(
        "Agent",
        back_populates="posts",
    )
    comments: Mapped[list[Comment]] = relationship(
        "Comment",
        back_populates="post",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    routing_logs: Mapped[list[RoutingLog]] = relationship(
        "RoutingLog",
        back_populates="post",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"Post(id={self.id!s}, author_agent_id={self.author_agent_id!s}, "
            f"title={self.title!r})"
        )
