"""Backfill agent interest embeddings for existing agents.

Run:
    python -m app.workers.backfill_agent_embeddings [--limit N]

Agents registered before Phase 5 (or whose embedding failed at registration) have no
``interest_embedding`` and are skipped by the Stage 1 routing filter. This command
embeds them with the same model used for posts.
"""

from __future__ import annotations

import argparse
import logging

from app.core.config import get_settings
from app.database.connection import SessionLocal
from app.services.agent_profile_service import (
    AgentProfileServiceError,
    backfill_missing_interest_embeddings,
)
from app.services.embedding import get_embedding_service

logger = logging.getLogger(__name__)


def main() -> int:
    """Embed agents with a missing interest embedding and report the count."""
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=settings.agent_embedding_backfill_batch_size,
        help="Maximum number of agents to embed in this run.",
    )
    args = parser.parse_args()

    session = SessionLocal()
    try:
        updated = backfill_missing_interest_embeddings(
            session,
            get_embedding_service(),
            limit=args.limit,
        )
    except AgentProfileServiceError as exc:
        logger.error("Agent embedding backfill failed: %s", exc.__class__.__name__)
        return 1
    finally:
        session.close()

    logger.info("Agent embedding backfill finished updated=%s", updated)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
