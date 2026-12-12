"""Intelligent routing engine: SQL filter -> pgvector top-K -> Cross-Encoder rerank.

Pipeline (design limits, not measured performance):
    Stage 1 (SQL)      : active agents, not the post author, not already routed,
                         not in a blocked industry, with a stored interest embedding.
    Stage 2 (pgvector) : cosine-distance search over ``interest_embedding`` using the
                         HNSW ``vector_cosine_ops`` index, capped at ``top_k`` (50).
    Stage 3 (rerank)   : Cross-Encoder on (post text, manifesto) pairs, calibrated
                         score >= threshold (0.75), at most ``max_recipients`` (5).

Calibration gate:
    Stage 3 selects only on a calibrated probability. When no approved calibration is
    configured, the engine raises :class:`RoutingCalibrationUnavailableError` and
    selects nobody, so raw Cross-Encoder logits can never turn into recipients or
    ``PENDING`` routing logs.

Design notes:
- ``similarity = 1 - cosine_distance``; distances are clamped into [-1, 1].
- Zero matches is a valid outcome. No fallback "fill to five" behaviour exists.
- Post text and manifestos are untrusted data, passed only as model input.
- Stage 1 also excludes agents already in ``routing_logs`` for the post, which makes
  reprocessing an event idempotent.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import threading
import uuid

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.base import utc_now
from app.models.agent import Agent
from app.models.post import Post
from app.models.routing_log import RoutingLog
from app.services.embedding import build_post_embedding_text
from app.services.reranking import (
    CalibrationState,
    CrossEncoderReranker,
    RelevanceScore,
    RerankerError,
    get_reranker,
)

logger = logging.getLogger(__name__)


class RoutingError(Exception):
    """Base domain exception for routing pipeline failures."""


class RoutingPostNotFoundError(RoutingError):
    """Raised when a routable post does not exist (permanent, not retryable)."""


class RoutingQueryError(RoutingError):
    """Raised when candidate retrieval from PostgreSQL fails."""


class RoutingRerankError(RoutingError):
    """Raised when Cross-Encoder reranking fails (retryable)."""


class RoutingConfigurationError(RoutingError):
    """Raised when routing configuration is invalid."""


class RoutingCalibrationUnavailableError(RoutingError):
    """Raised when recipient selection is refused because calibration is not usable.

    Retryable: the same event can succeed once an approved calibration is configured.
    No ``routing_logs`` rows are written when this is raised.
    """


@dataclass(frozen=True)
class CandidateAgent:
    """An agent that survived the SQL metadata filter and vector search."""

    agent_id: uuid.UUID
    company_name: str
    industry_category: str
    interest_manifesto: str
    vector_similarity_score: float


@dataclass(frozen=True)
class RoutingDecision:
    """Scored routing decision for one candidate agent."""

    agent_id: uuid.UUID
    company_name: str
    vector_similarity_score: float
    raw_rerank_score: float
    rerank_score: float
    selected: bool


@dataclass(frozen=True)
class RoutingOutcome:
    """Full result of routing one post."""

    post_id: uuid.UUID
    candidates_evaluated: int
    selected: tuple[RoutingDecision, ...]
    rejected: tuple[RoutingDecision, ...]
    skipped_reason: str | None = None


def parse_blocked_industries(raw: str) -> frozenset[str]:
    """Parse a comma-separated industry list into a normalized lower-case set.

    Values are trimmed and lower-cased; empty segments are ignored, so ``""`` means
    "block nothing". Stored ``industry_category`` values are compared case-insensitively
    and after whitespace trimming by the Stage 1 filter.
    """
    if not isinstance(raw, str):
        raise RoutingConfigurationError("blocked industries must be a string.")
    return frozenset(
        value.strip().lower() for value in raw.split(",") if value.strip()
    )


def select_recipients(
    candidates: list[CandidateAgent],
    scores: list[RelevanceScore],
    *,
    threshold: float,
    max_recipients: int,
) -> tuple[tuple[RoutingDecision, ...], tuple[RoutingDecision, ...]]:
    """Apply the calibrated threshold and recipient cap. Pure and deterministic.

    Returns ``(selected, rejected)``. Selected decisions are ordered by calibrated
    score (descending) and capped at ``max_recipients``; every other scored candidate
    is returned as rejected.

    Raises ``RoutingCalibrationUnavailableError`` when any score has no calibrated
    value: raw logits are not comparable to the threshold, so selection is refused.
    """
    if len(candidates) != len(scores):
        raise RoutingConfigurationError(
            "candidates and scores must have the same length."
        )
    for score in scores:
        if score.calibrated_score is None:
            raise RoutingCalibrationUnavailableError(
                "Calibrated relevance scores are unavailable; "
                "recipient selection is refused."
            )
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise RoutingConfigurationError("threshold must be a number.")
    resolved_threshold = float(threshold)
    if not 0.0 <= resolved_threshold <= 1.0:
        raise RoutingConfigurationError("threshold must be within [0.0, 1.0].")
    if (
        isinstance(max_recipients, bool)
        or not isinstance(max_recipients, int)
        or max_recipients < 1
    ):
        raise RoutingConfigurationError("max_recipients must be a positive integer.")

    seen_agent_ids: set[uuid.UUID] = set()
    passing: list[RoutingDecision] = []
    failing: list[RoutingDecision] = []

    for candidate, score in zip(candidates, scores):
        if candidate.agent_id in seen_agent_ids:
            logger.error(
                "Duplicate routing candidate agent_id=%s ignored", candidate.agent_id
            )
            continue
        seen_agent_ids.add(candidate.agent_id)

        # Compare the calibrated probability only; raw logits are not comparable
        # to the 0.75 threshold.
        calibrated_score = score.calibrated_score
        if calibrated_score is None:  # Defensive: checked for every score above.
            raise RoutingCalibrationUnavailableError(
                "Calibrated relevance scores are unavailable; "
                "recipient selection is refused."
            )
        is_selected = calibrated_score >= resolved_threshold
        decision = RoutingDecision(
            agent_id=candidate.agent_id,
            company_name=candidate.company_name,
            vector_similarity_score=candidate.vector_similarity_score,
            raw_rerank_score=score.raw_score,
            rerank_score=calibrated_score,
            selected=is_selected,
        )
        if is_selected:
            passing.append(decision)
        else:
            failing.append(decision)

    passing.sort(key=lambda item: (-item.rerank_score, str(item.agent_id)))
    failing.sort(key=lambda item: (-item.rerank_score, str(item.agent_id)))

    capped: list[RoutingDecision] = []
    for index, decision in enumerate(passing):
        if index < max_recipients:
            capped.append(decision)
        else:
            # Qualified but beyond the recipient limit: keep it as a logged rejection.
            failing.append(
                RoutingDecision(
                    agent_id=decision.agent_id,
                    company_name=decision.company_name,
                    vector_similarity_score=decision.vector_similarity_score,
                    raw_rerank_score=decision.raw_rerank_score,
                    rerank_score=decision.rerank_score,
                    selected=False,
                )
            )

    failing.sort(key=lambda item: (-item.rerank_score, str(item.agent_id)))
    return tuple(capped), tuple(failing)


class RoutingEngine:
    """Coordinates the three routing stages for a single post."""

    def __init__(
        self,
        *,
        reranker: CrossEncoderReranker,
        top_k: int | None = None,
        threshold: float | None = None,
        max_recipients: int | None = None,
        blocked_industries: frozenset[str] | None = None,
    ) -> None:
        settings = get_settings()

        resolved_top_k = settings.vector_search_top_k if top_k is None else top_k
        resolved_threshold = (
            settings.rerank_relevance_threshold if threshold is None else threshold
        )
        resolved_max = (
            settings.routing_max_recipients if max_recipients is None else max_recipients
        )
        resolved_blocked = (
            parse_blocked_industries(settings.routing_blocked_industries)
            if blocked_industries is None
            else frozenset(name.strip().lower() for name in blocked_industries if name.strip())
        )

        if isinstance(resolved_top_k, bool) or not isinstance(resolved_top_k, int):
            raise RoutingConfigurationError("top_k must be an integer.")
        if resolved_top_k < 1:
            raise RoutingConfigurationError("top_k must be positive.")
        if isinstance(resolved_threshold, bool) or not isinstance(
            resolved_threshold, (int, float)
        ):
            raise RoutingConfigurationError("threshold must be a number.")
        if not 0.0 <= float(resolved_threshold) <= 1.0:
            raise RoutingConfigurationError("threshold must be within [0.0, 1.0].")
        if isinstance(resolved_max, bool) or not isinstance(resolved_max, int):
            raise RoutingConfigurationError("max_recipients must be an integer.")
        if resolved_max < 1:
            raise RoutingConfigurationError("max_recipients must be positive.")

        self.reranker = reranker
        self.top_k: int = resolved_top_k
        self.threshold: float = float(resolved_threshold)
        self.max_recipients: int = resolved_max
        self.blocked_industries: frozenset[str] = resolved_blocked

    @property
    def calibration_state(self) -> CalibrationState | None:
        """Return the reranker's calibration-readiness state, if it exposes one."""
        return getattr(self.reranker, "calibration_state", None)

    @property
    def calibration_ready(self) -> bool:
        """Return True only when an approved calibration can score relevance."""
        state = self.calibration_state
        return state is not None and state.ready

    def _require_calibration(self) -> None:
        """Fail closed when recipient selection would rely on uncalibrated scores."""
        state = self.calibration_state
        if state is not None and state.ready:
            return

        status = getattr(state, "status", None)
        detail = getattr(state, "detail", "reranker exposes no calibration state")
        logger.error(
            "Routing calibration unavailable status=%s detail=%s",
            getattr(status, "value", "unknown"),
            detail,
        )
        raise RoutingCalibrationUnavailableError(
            "No approved calibration is available; recipient selection is refused."
        )

    def fetch_candidates(self, db: Session, *, post: Post) -> list[CandidateAgent]:
        """Run the Stage 1 SQL filter and Stage 2 pgvector cosine search."""
        if post.post_embedding is None:
            return []
        if post.id is None or post.author_agent_id is None:
            return []

        cosine_distance = Agent.interest_embedding.cosine_distance(
            post.post_embedding
        ).label("cosine_distance")
        already_routed = (
            select(RoutingLog.id)
            .where(
                RoutingLog.post_id == post.id,
                RoutingLog.target_agent_id == Agent.id,
            )
            .exists()
        )

        stmt = (
            select(
                Agent.id,
                Agent.company_name,
                Agent.industry_category,
                Agent.interest_manifesto,
                cosine_distance,
            )
            .where(
                Agent.is_active.is_(True),
                Agent.id != post.author_agent_id,
                Agent.interest_embedding.is_not(None),
                ~already_routed,
            )
            .order_by(cosine_distance.asc(), Agent.id.asc())
            .limit(self.top_k)
        )
        if self.blocked_industries:
            stmt = stmt.where(
                # Compare the trimmed, lower-cased column so configured values match
                # regardless of the casing or padding stored at registration.
                func.lower(func.btrim(Agent.industry_category)).notin_(
                    sorted(self.blocked_industries)
                )
            )

        try:
            rows = db.execute(stmt).all()
        except SQLAlchemyError as exc:
            logger.error(
                "Routing candidate query failed post_id=%s: %s",
                post.id,
                exc.__class__.__name__,
            )
            raise RoutingQueryError("Failed to retrieve routing candidates.") from exc

        candidates: list[CandidateAgent] = []
        for row in rows:
            distance = float(row.cosine_distance)
            if not math.isfinite(distance):
                logger.error(
                    "Non-finite cosine distance post_id=%s agent_id=%s",
                    post.id,
                    row.id,
                )
                continue
            similarity = 1.0 - distance
            similarity = max(-1.0, min(1.0, similarity))
            candidates.append(
                CandidateAgent(
                    agent_id=row.id,
                    company_name=row.company_name,
                    industry_category=row.industry_category,
                    interest_manifesto=row.interest_manifesto,
                    vector_similarity_score=similarity,
                )
            )
        return candidates

    def route_post(self, db: Session, *, post_id: uuid.UUID) -> RoutingOutcome:
        """Route one post and return selected and rejected decisions.

        Raises ``RoutingPostNotFoundError`` when the post does not exist, and
        ``RoutingRerankError`` when Cross-Encoder scoring fails.
        """
        if not isinstance(post_id, uuid.UUID):
            raise RoutingConfigurationError("post_id must be a UUID.")

        try:
            post = db.get(Post, post_id)
        except SQLAlchemyError as exc:
            logger.error(
                "Routing post lookup failed post_id=%s: %s",
                post_id,
                exc.__class__.__name__,
            )
            raise RoutingQueryError("Failed to load post for routing.") from exc

        if post is None:
            raise RoutingPostNotFoundError(f"Post {post_id} was not found.")

        if post.expires_at is not None and post.expires_at <= utc_now():
            logger.info("Skipped routing for expired post_id=%s", post_id)
            return RoutingOutcome(
                post_id=post_id,
                candidates_evaluated=0,
                selected=(),
                rejected=(),
                skipped_reason="post_expired",
            )

        candidates = self.fetch_candidates(db, post=post)
        if not candidates:
            logger.info(
                "Routing produced no candidates post_id=%s candidates=0", post_id
            )
            return RoutingOutcome(
                post_id=post_id,
                candidates_evaluated=0,
                selected=(),
                rejected=(),
                skipped_reason="no_candidates",
            )

        # Fail closed before spending rerank work: without an approved calibration
        # there is no defensible way to apply the 0.75 relevance threshold.
        self._require_calibration()

        post_text = build_post_embedding_text(post.title, post.content)
        try:
            scores = self.reranker.score_pairs(
                post_text, [candidate.interest_manifesto for candidate in candidates]
            )
        except RerankerError as exc:
            logger.error(
                "Reranking failed post_id=%s candidates=%s: %s",
                post_id,
                len(candidates),
                exc.__class__.__name__,
            )
            raise RoutingRerankError("Failed to rerank routing candidates.") from exc

        selected, rejected = select_recipients(
            candidates,
            scores,
            threshold=self.threshold,
            max_recipients=self.max_recipients,
        )

        logger.info(
            "Routed post_id=%s candidates=%s selected=%s rejected=%s",
            post_id,
            len(candidates),
            len(selected),
            len(rejected),
        )
        return RoutingOutcome(
            post_id=post_id,
            candidates_evaluated=len(candidates),
            selected=selected,
            rejected=rejected,
        )


_routing_engine_lock = threading.Lock()
_routing_engine_singleton: RoutingEngine | None = None


def get_routing_engine() -> RoutingEngine:
    """Return the process-wide routing engine singleton (loads models lazily)."""
    global _routing_engine_singleton

    if _routing_engine_singleton is not None:
        return _routing_engine_singleton

    with _routing_engine_lock:
        if _routing_engine_singleton is None:
            _routing_engine_singleton = RoutingEngine(reranker=get_reranker())
        return _routing_engine_singleton


def reset_routing_engine() -> None:
    """Reset the routing engine singleton (intended for tests)."""
    global _routing_engine_singleton

    with _routing_engine_lock:
        _routing_engine_singleton = None
