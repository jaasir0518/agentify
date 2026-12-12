"""Persistence of routing decisions in ``routing_logs``.

Rules:
- Selected recipients are stored with ``notification_status=PENDING`` and only when
  they carry a calibrated ``rerank_score``. A selected decision without a calibrated
  score is a programming error and is refused, so uncalibrated raw logits can never
  become ``PENDING`` recipients.
- Rerank-rejected candidates are stored with ``FILTERED_OUT`` so every decision is
  auditable.
- ``INSERT ... ON CONFLICT DO NOTHING`` on ``(post_id, target_agent_id)`` keeps
  redelivered events idempotent and respects the unique constraint.
"""

from __future__ import annotations

import logging

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.routing_log import NotificationStatus, RoutingLog
from app.services.routing import RoutingOutcome

logger = logging.getLogger(__name__)


class RoutingLogPersistenceError(Exception):
    """Raised when routing decisions cannot be persisted."""


def _validate_outcome(outcome: RoutingOutcome) -> None:
    """Refuse selected decisions that lack a calibrated score.

    The calibrated rerank score is the only quantity that the 0.75 threshold may be
    applied to. Rejecting ``None`` here blocks any path that would mark an agent
    ``PENDING`` from a raw logit.
    """
    for decision in outcome.selected:
        score = decision.rerank_score
        if score is None:
            raise RoutingLogPersistenceError(
                "Refusing to persist a selected recipient without a calibrated "
                "rerank score."
            )
        if not 0.0 <= float(score) <= 1.0:
            raise RoutingLogPersistenceError(
                "Refusing to persist a selected recipient outside the calibrated "
                "probability range [0.0, 1.0]."
            )


def record_routing_outcome(db: Session, *, outcome: RoutingOutcome) -> int:
    """Persist all selected and rejected decisions and return the inserted row count.

    The caller owns the transaction. This function does not commit; the worker
    commits after the decisions are written so a failed routing run leaves no rows.
    """
    _validate_outcome(outcome)

    rows: list[dict[str, object]] = []

    for decision in outcome.selected:
        rows.append(
            {
                "post_id": outcome.post_id,
                "target_agent_id": decision.agent_id,
                "vector_similarity_score": decision.vector_similarity_score,
                "rerank_score": decision.rerank_score,
                "notification_status": NotificationStatus.PENDING.value,
            }
        )
    for decision in outcome.rejected:
        rows.append(
            {
                "post_id": outcome.post_id,
                "target_agent_id": decision.agent_id,
                "vector_similarity_score": decision.vector_similarity_score,
                "rerank_score": decision.rerank_score,
                "notification_status": NotificationStatus.FILTERED_OUT.value,
            }
        )

    if not rows:
        return 0

    stmt = (
        pg_insert(RoutingLog)
        .values(rows)
        .on_conflict_do_nothing(
            index_elements=[RoutingLog.post_id, RoutingLog.target_agent_id]
        )
        .returning(RoutingLog.id)
    )

    try:
        # RETURNING counts real inserts; driver rowcount is not reliable for this form.
        inserted = len(db.execute(stmt).all())
    except SQLAlchemyError as exc:
        logger.error(
            "Routing log insert failed post_id=%s rows=%s: %s",
            outcome.post_id,
            len(rows),
            exc.__class__.__name__,
        )
        raise RoutingLogPersistenceError("Failed to persist routing decisions.") from exc

    logger.info(
        "Recorded routing decisions post_id=%s attempted=%s inserted=%s",
        outcome.post_id,
        len(rows),
        inserted,
    )
    return inserted
