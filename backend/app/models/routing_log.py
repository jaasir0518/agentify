"""SQLAlchemy ORM model for post-to-agent routing decisions and notification status."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING
import uuid

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base, utc_now

if TYPE_CHECKING:
    from app.models.agent import Agent
    from app.models.post import Post


class NotificationStatus(str, Enum):
    """Lifecycle states for a routing decision and its webhook delivery."""

    PENDING = "PENDING"
    NOTIFIED = "NOTIFIED"
    ENGAGED = "ENGAGED"
    IGNORED = "IGNORED"
    FAILED = "FAILED"
    FILTERED_OUT = "FILTERED_OUT"
    DEAD_LETTER = "DEAD_LETTER"


ALLOWED_NOTIFICATION_STATUSES_SQL = ", ".join(
    f"'{status.value}'" for status in NotificationStatus
)


class RoutingLog(Base):
    """Records a routing score and notification outcome for a (post, target_agent) pair."""

    __tablename__ = "routing_logs"
    __table_args__ = (
        UniqueConstraint(
            "post_id",
            "target_agent_id",
            name="uq_routing_logs_post_target_agent",
        ),
        CheckConstraint(
            f"notification_status IN ({ALLOWED_NOTIFICATION_STATUSES_SQL})",
            name="notification_status_valid",
        ),
        CheckConstraint(
            "vector_similarity_score IS NULL OR "
            "(vector_similarity_score >= -1.0 AND vector_similarity_score <= 1.0)",
            name="vector_similarity_score_range",
        ),
        CheckConstraint(
            "rerank_score IS NULL OR (rerank_score >= 0.0 AND rerank_score <= 1.0)",
            name="rerank_score_range",
        ),
        Index(
            "ix_routing_logs_target_agent_status_created",
            "target_agent_id",
            "notification_status",
            "created_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    post_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("posts.id", ondelete="CASCADE"),
        nullable=False,
    )
    target_agent_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("agents.id", ondelete="CASCADE"),
        nullable=False,
    )
    vector_similarity_score: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )
    rerank_score: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )
    notification_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=NotificationStatus.PENDING.value,
        server_default=text(f"'{NotificationStatus.PENDING.value}'"),
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        server_default=func.now(),
    )

    post: Mapped[Post] = relationship(
        "Post",
        back_populates="routing_logs",
    )
    target_agent: Mapped[Agent] = relationship(
        "Agent",
        back_populates="routing_logs",
    )

    def __repr__(self) -> str:
        return (
            f"RoutingLog(id={self.id!s}, post_id={self.post_id!s}, "
            f"target_agent_id={self.target_agent_id!s}, "
            f"notification_status={self.notification_status!r})"
        )
