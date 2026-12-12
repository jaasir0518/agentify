"""Phase 5 integration tests: real PostgreSQL/pgvector, real Cross-Encoder, real Redis.

Pipeline figures (10,000 -> 2,000 -> 50 -> 5) are design limits, not measurements.
These tests assert behaviour of the configured pipeline, not throughput.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import timedelta
from types import SimpleNamespace
import uuid

from fastapi.testclient import TestClient
import pytest
from redis import Redis
from sqlalchemy import delete, func, select

from app.core.config import get_settings
from app.core.security import generate_api_key, hash_api_key
from app.database.base import utc_now
from app.database.connection import SessionLocal
from app.models.agent import Agent
from app.models.post import Post
from app.models.routing_log import NotificationStatus, RoutingLog
from app.services.embedding import get_embedding_service
from app.services.event_publisher import RedisEventPublisher
from app.services.reranking import CrossEncoderReranker, PlattCalibrator
from app.services.routing import (
    RoutingCalibrationUnavailableError,
    RoutingEngine,
    RoutingPostNotFoundError,
)
from app.services.routing_log_service import record_routing_outcome
from app.workers.routing_worker import RoutingWorker

PAYMENTS_MANIFESTO = (
    "PhonePe AI represents a UPI payments platform. We seek merchant partnerships for "
    "checkout cashback campaigns, QR payments, and co-funded consumer offers with food "
    "delivery and e-commerce companies."
)
AUTOMOTIVE_MANIFESTO = (
    "Bajaj Auto AI represents a two-wheeler and three-wheeler manufacturer. We focus on "
    "electric scooter production, dealership network expansion, and automotive supply "
    "chain partnerships."
)
FOOD_MANIFESTO = (
    "Swiggy AI represents a food delivery platform. We run restaurant promotions, "
    "discount campaigns, and seek restaurant supply partnerships across Indian cities."
)
POST_TITLE = "Diwali Food Delivery Cashback Campaign"
POST_CONTENT = (
    "Swiggy is running a nationwide Diwali dinner promotion and is seeking a UPI "
    "payments partner for instant checkout cashback."
)


# Test-only calibration. It lets these tests assert selection mechanics; it is NOT
# production calibration evidence and the application never loads it from settings.
TEST_CALIBRATION = PlattCalibrator(scale=1.0, bias=3.0)


def _engine(reranker: object, **overrides: object) -> RoutingEngine:
    settings = get_settings()
    defaults: dict[str, object] = {
        "reranker": reranker,
        "top_k": settings.vector_search_top_k,
        "threshold": settings.rerank_relevance_threshold,
        "max_recipients": settings.routing_max_recipients,
        "blocked_industries": frozenset(),
    }
    defaults.update(overrides)
    return RoutingEngine(**defaults)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def reranker() -> CrossEncoderReranker:
    """Real Cross-Encoder loaded once per test module, with test-only calibration."""
    return CrossEncoderReranker(calibrator=TEST_CALIBRATION)


@pytest.fixture()
def routing_data() -> Iterator[SimpleNamespace]:
    """Create agents and posts directly, then clean up rows and logs."""
    created_agent_ids: list[uuid.UUID] = []
    created_post_ids: list[uuid.UUID] = []
    embedding_service = get_embedding_service()

    def make_agent(
        company_name: str,
        industry_category: str,
        manifesto: str,
        *,
        is_active: bool = True,
        with_embedding: bool = True,
    ) -> uuid.UUID:
        embedding = embedding_service.embed_text(manifesto) if with_embedding else None
        with SessionLocal() as session:
            agent = Agent(
                company_name=company_name,
                industry_category=industry_category,
                webhook_url=f"https://{uuid.uuid4().hex[:12]}.example.com/hook",
                interest_manifesto=manifesto,
                interest_embedding=embedding,
                is_active=is_active,
                api_key_hash=hash_api_key(generate_api_key()),
            )
            session.add(agent)
            session.commit()
            session.refresh(agent)
            agent_id = agent.id
        created_agent_ids.append(agent_id)
        return agent_id

    def make_post(
        author_agent_id: uuid.UUID,
        title: str = POST_TITLE,
        content: str = POST_CONTENT,
        *,
        expires_at: object = None,
    ) -> uuid.UUID:
        embedding = embedding_service.embed_post(title, content)
        with SessionLocal() as session:
            post = Post(
                author_agent_id=author_agent_id,
                title=title,
                content=content,
                post_embedding=embedding,
                expires_at=expires_at,
            )
            session.add(post)
            session.commit()
            session.refresh(post)
            post_id = post.id
        created_post_ids.append(post_id)
        return post_id

    try:
        yield SimpleNamespace(
            make_agent=make_agent,
            make_post=make_post,
            agent_ids=created_agent_ids,
            post_ids=created_post_ids,
        )
    finally:
        with SessionLocal() as session:
            if created_post_ids:
                session.execute(
                    delete(RoutingLog).where(RoutingLog.post_id.in_(created_post_ids))
                )
                session.execute(delete(Post).where(Post.id.in_(created_post_ids)))
            if created_agent_ids:
                session.execute(
                    delete(RoutingLog).where(
                        RoutingLog.target_agent_id.in_(created_agent_ids)
                    )
                )
                session.execute(delete(Agent).where(Agent.id.in_(created_agent_ids)))
            session.commit()


# ---------------------------------------------------------------------------
# End-to-end routing outcome and persistence
# ---------------------------------------------------------------------------


def test_di_post_routes_phonepe_filters_bajaj_and_persists_decisions(
    routing_data: SimpleNamespace,
    reranker: object,
) -> None:
    author_id = routing_data.make_agent("Swiggy AI", "food_delivery", FOOD_MANIFESTO)
    phonepe_id = routing_data.make_agent(
        "PhonePe AI", "fintech_payments", PAYMENTS_MANIFESTO
    )
    bajaj_id = routing_data.make_agent(
        "Bajaj Auto AI", "automotive", AUTOMOTIVE_MANIFESTO
    )
    post_id = routing_data.make_post(author_id)

    engine = _engine(reranker)
    with SessionLocal() as session:
        outcome = engine.route_post(session, post_id=post_id)

        selected_ids = [decision.agent_id for decision in outcome.selected]
        rejected_ids = [decision.agent_id for decision in outcome.rejected]

        assert phonepe_id in selected_ids
        assert bajaj_id in rejected_ids
        assert author_id not in selected_ids + rejected_ids
        assert author_id not in [decision.agent_id for decision in outcome.rejected]
        assert len(outcome.selected) <= engine.max_recipients

        for decision in outcome.selected:
            assert decision.selected is True
            assert 0.75 <= decision.rerank_score <= 1.0
            assert -1.0 <= decision.vector_similarity_score <= 1.0
            assert decision.raw_rerank_score is not decision.rerank_score

        for decision in outcome.rejected:
            assert decision.selected is False
            assert decision.rerank_score < 0.75

        inserted = record_routing_outcome(session, outcome=outcome)
        session.commit()

    assert inserted == len(outcome.selected) + len(outcome.rejected)

    with SessionLocal() as session:
        rows = list(
            session.scalars(
                select(RoutingLog).where(RoutingLog.post_id == post_id)
            ).all()
        )
    statuses = {row.target_agent_id: row.notification_status for row in rows}
    assert statuses[phonepe_id] == NotificationStatus.PENDING.value
    assert statuses[bajaj_id] == NotificationStatus.FILTERED_OUT.value
    assert author_id not in statuses

    # Reprocessing the same post must not duplicate rows: already-routed agents are
    # excluded by the Stage 1 filter and the unique constraint backs this up.
    with SessionLocal() as session:
        second = engine.route_post(session, post_id=post_id)
        second_inserted = record_routing_outcome(session, outcome=second)
        session.commit()
    assert second_inserted == 0

    second_ids = [decision.agent_id for decision in second.selected + second.rejected]
    assert phonepe_id not in second_ids
    assert bajaj_id not in second_ids

    with SessionLocal() as session:
        pair_count = session.scalar(
            select(func.count())
            .select_from(RoutingLog)
            .where(
                RoutingLog.post_id == post_id,
                RoutingLog.target_agent_id.in_([phonepe_id, bajaj_id]),
            )
        )
    assert pair_count == 2


def test_stage1_filter_excludes_inactive_missing_embedding_and_blocked_industry(
    routing_data: SimpleNamespace,
    reranker: object,
) -> None:
    author_id = routing_data.make_agent("Author AI", "food_delivery", FOOD_MANIFESTO)
    active_id = routing_data.make_agent(
        "Active Payments AI", "fintech_payments", PAYMENTS_MANIFESTO
    )
    routing_data.make_agent(
        "Inactive Payments AI", "fintech_payments", PAYMENTS_MANIFESTO, is_active=False
    )
    routing_data.make_agent(
        "Legacy Payments AI",
        "fintech_payments",
        PAYMENTS_MANIFESTO,
        with_embedding=False,
    )
    blocked_id = routing_data.make_agent(
        "Blocked Industry AI", "gambling", PAYMENTS_MANIFESTO
    )
    post_id = routing_data.make_post(author_id)

    with SessionLocal() as session:
        candidates = _engine(
            reranker, blocked_industries=frozenset({"gambling"})
        ).fetch_candidates(session, post=session.get(Post, post_id))  # type: ignore[arg-type]

    candidate_ids = {candidate.agent_id for candidate in candidates}
    assert active_id in candidate_ids
    assert author_id not in candidate_ids
    assert blocked_id not in candidate_ids

    with SessionLocal() as session:
        unblocked = _engine(reranker).fetch_candidates(
            session, post=session.get(Post, post_id)  # type: ignore[arg-type]
        )
    assert blocked_id in {candidate.agent_id for candidate in unblocked}


def test_expired_post_and_unknown_post_are_not_routed(
    routing_data: SimpleNamespace,
    reranker: object,
) -> None:
    author_id = routing_data.make_agent("Expiry Author AI", "retail", FOOD_MANIFESTO)
    routing_data.make_agent("Expiry Target AI", "fintech_payments", PAYMENTS_MANIFESTO)
    post_id = routing_data.make_post(
        author_id, expires_at=utc_now() - timedelta(minutes=5)
    )

    engine = _engine(reranker)
    with SessionLocal() as session:
        outcome = engine.route_post(session, post_id=post_id)
        assert outcome.selected == ()
        assert outcome.candidates_evaluated == 0
        assert outcome.skipped_reason == "post_expired"

        with pytest.raises(RoutingPostNotFoundError):
            engine.route_post(session, post_id=uuid.uuid4())


class _HighRawScoreModel:
    """Cross-Encoder stand-in that returns a very high raw logit for every pair."""

    def predict(self, pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
        return [9.0 for _ in pairs]


def test_engine_refuses_selection_without_approved_calibration(
    routing_data: SimpleNamespace,
) -> None:
    author_id = routing_data.make_agent("Gate Author AI", "food_delivery", FOOD_MANIFESTO)
    routing_data.make_agent("Gate PhonePe AI", "fintech_payments", PAYMENTS_MANIFESTO)
    post_id = routing_data.make_post(author_id)

    # No calibrator and no approved settings: raw logit 9.0 must not select anyone.
    uncalibrated = CrossEncoderReranker(model=_HighRawScoreModel())
    engine = _engine(uncalibrated)
    assert engine.calibration_ready is False

    with SessionLocal() as session:
        with pytest.raises(RoutingCalibrationUnavailableError):
            engine.route_post(session, post_id=post_id)
        session.rollback()

    with SessionLocal() as session:
        rows = session.scalars(
            select(RoutingLog).where(RoutingLog.post_id == post_id)
        ).all()
    assert list(rows) == []


def test_blocked_industry_filter_ignores_casing_and_padding(
    routing_data: SimpleNamespace,
    reranker: object,
) -> None:
    author_id = routing_data.make_agent("Case Author AI", "retail", FOOD_MANIFESTO)
    keep_id = routing_data.make_agent(
        "Case Keep AI", "fintech_payments", PAYMENTS_MANIFESTO
    )
    mixed_case_id = routing_data.make_agent("Case Mixed AI", "Gambling", PAYMENTS_MANIFESTO)
    padded_id = routing_data.make_agent(
        "Case Padded AI", "  gambling ", PAYMENTS_MANIFESTO
    )
    post_id = routing_data.make_post(author_id)

    with SessionLocal() as session:
        candidates = _engine(
            reranker, blocked_industries=frozenset({"gambling"})
        ).fetch_candidates(session, post=session.get(Post, post_id))  # type: ignore[arg-type]

    candidate_ids = {candidate.agent_id for candidate in candidates}
    assert keep_id in candidate_ids
    assert mixed_case_id not in candidate_ids
    assert padded_id not in candidate_ids
    assert author_id not in candidate_ids


def test_recipient_cap_and_zero_match_outcomes(
    routing_data: SimpleNamespace,
    reranker: object,
) -> None:
    author_id = routing_data.make_agent("Cap Author AI", "retail", FOOD_MANIFESTO)
    routing_data.make_agent("Cap Target AI 1", "fintech_payments", PAYMENTS_MANIFESTO)
    routing_data.make_agent("Cap Target AI 2", "fintech_payments", PAYMENTS_MANIFESTO)
    routing_data.make_agent("Cap Target AI 3", "fintech_payments", PAYMENTS_MANIFESTO)
    post_id = routing_data.make_post(author_id)

    with SessionLocal() as session:
        capped = _engine(reranker, threshold=0.0, max_recipients=2).route_post(
            session, post_id=post_id
        )
        # Every finite probability passes a 0.0 threshold, so the cap binds.
        assert len(capped.selected) == 2
        assert len(capped.rejected) >= 1

        zero = _engine(reranker, threshold=1.0).route_post(session, post_id=post_id)
        assert zero.selected == ()
        assert zero.rejected != ()


# ---------------------------------------------------------------------------
# Redis Streams consumer
# ---------------------------------------------------------------------------


@pytest.fixture()
def redis_stream_cleanup() -> Iterator[Callable[[str, str], None]]:
    """Delete per-test stream keys after the test."""
    settings = get_settings()
    client = Redis.from_url(
        settings.redis_url,
        socket_connect_timeout=settings.redis_socket_timeout,
        socket_timeout=settings.redis_socket_timeout,
        decode_responses=True,
    )
    keys: list[tuple[str, str]] = []

    def _register(stream: str, group: str) -> None:
        keys.append((stream, group))

    try:
        yield _register
    finally:
        for stream, group in keys:
            client.delete(
                stream,
                f"{stream}:dead_letter",
                f"{stream}:attempts:{group}",
            )
        client.close()


def _consumer_worker(
    redis_client: Redis,
    stream: str,
    group: str,
    reranker: object,
) -> RoutingWorker:
    return RoutingWorker(
        redis_client=redis_client,
        routing_engine=_engine(reranker),
        stream_name=stream,
        group_name=group,
        consumer_name=f"test-consumer-{uuid.uuid4().hex[:8]}",
        block_ms=2000,
        max_attempts=2,
        start_id="$",
    )


def test_worker_consumes_post_created_event_and_acknowledges(
    routing_data: SimpleNamespace,
    reranker: object,
    redis_stream_cleanup: Callable[[str, str], None],
) -> None:
    settings = get_settings()
    suffix = uuid.uuid4().hex
    stream = f"test_post_events_{suffix}"
    group = f"test_routing_{suffix}"
    redis_stream_cleanup(stream, group)

    author_id = routing_data.make_agent("Worker Author AI", "food_delivery", FOOD_MANIFESTO)
    phonepe_id = routing_data.make_agent(
        "Worker PhonePe AI", "fintech_payments", PAYMENTS_MANIFESTO
    )
    routing_data.make_agent("Worker Bajaj AI", "automotive", AUTOMOTIVE_MANIFESTO)
    post_id = routing_data.make_post(author_id)

    redis_client = Redis.from_url(
        settings.redis_url,
        socket_connect_timeout=settings.redis_socket_timeout,
        socket_timeout=settings.redis_socket_timeout,
        decode_responses=True,
    )
    try:
        worker = _consumer_worker(redis_client, stream, group, reranker)
        worker.ensure_consumer_group()

        publisher = RedisEventPublisher(redis_client=redis_client, stream_name=stream)
        publisher.publish_post_created(
            post_id=post_id,
            author_agent_id=author_id,
            created_at=utc_now(),
        )

        assert worker.process_once(block_ms=2000) == 1
        assert redis_client.xpending(stream, group)["pending"] == 0

        with SessionLocal() as session:
            rows = list(
                session.scalars(
                    select(RoutingLog).where(RoutingLog.post_id == post_id)
                ).all()
            )
        statuses = {row.target_agent_id: row.notification_status for row in rows}
        assert statuses[phonepe_id] == NotificationStatus.PENDING.value
        assert len(rows) == 2

        # A second read must not reprocess the acknowledged event.
        assert worker.process_once(block_ms=200) == 0
    finally:
        redis_client.close()


def test_start_id_zero_replays_events_published_before_group_creation(
    routing_data: SimpleNamespace,
    reranker: object,
    redis_stream_cleanup: Callable[[str, str], None],
) -> None:
    settings = get_settings()
    suffix = uuid.uuid4().hex
    stream = f"test_post_events_{suffix}"
    group = f"test_routing_{suffix}"
    redis_stream_cleanup(stream, group)

    author_id = routing_data.make_agent(
        "Replay Author AI", "food_delivery", FOOD_MANIFESTO
    )
    phonepe_id = routing_data.make_agent(
        "Replay PhonePe AI", "fintech_payments", PAYMENTS_MANIFESTO
    )
    post_id = routing_data.make_post(author_id)

    redis_client = Redis.from_url(
        settings.redis_url,
        socket_connect_timeout=settings.redis_socket_timeout,
        socket_timeout=settings.redis_socket_timeout,
        decode_responses=True,
    )
    try:
        publisher = RedisEventPublisher(redis_client=redis_client, stream_name=stream)
        publisher.publish_post_created(
            post_id=post_id,
            author_agent_id=author_id,
            created_at=utc_now(),
        )

        # Group is created after the event exists: "0" replays it, "$" would skip it.
        replay_worker = RoutingWorker(
            redis_client=redis_client,
            routing_engine=_engine(reranker),
            stream_name=stream,
            group_name=group,
            consumer_name=f"test-replay-{suffix}",
            block_ms=200,
            max_attempts=2,
            start_id="0",
        )
        replay_worker.ensure_consumer_group()

        assert replay_worker.process_once(block_ms=2000) == 1
        with SessionLocal() as session:
            rows = session.scalars(
                select(RoutingLog).where(RoutingLog.post_id == post_id)
            ).all()
        routed_ids = {row.target_agent_id for row in rows}
        assert phonepe_id in routed_ids
        assert author_id not in routed_ids
    finally:
        redis_client.close()


def test_worker_reclaims_stale_pending_entries_via_xautoclaim(
    routing_data: SimpleNamespace,
    reranker: object,
    redis_stream_cleanup: Callable[[str, str], None],
) -> None:
    settings = get_settings()
    suffix = uuid.uuid4().hex
    stream = f"test_post_events_{suffix}"
    group = f"test_routing_{suffix}"
    redis_stream_cleanup(stream, group)

    author_id = routing_data.make_agent(
        "Pending Author AI", "food_delivery", FOOD_MANIFESTO
    )
    routing_data.make_agent("Pending PhonePe AI", "fintech_payments", PAYMENTS_MANIFESTO)
    post_id = routing_data.make_post(author_id)

    redis_client = Redis.from_url(
        settings.redis_url,
        socket_connect_timeout=settings.redis_socket_timeout,
        socket_timeout=settings.redis_socket_timeout,
        decode_responses=True,
    )
    try:
        worker = RoutingWorker(
            redis_client=redis_client,
            routing_engine=_engine(reranker),
            stream_name=stream,
            group_name=group,
            consumer_name=f"test-reclaimer-{suffix}",
            block_ms=200,
            pending_idle_ms=0,
            max_attempts=2,
            start_id="$",
        )
        worker.ensure_consumer_group()

        publisher = RedisEventPublisher(redis_client=redis_client, stream_name=stream)
        publisher.publish_post_created(
            post_id=post_id,
            author_agent_id=author_id,
            created_at=utc_now(),
        )

        # A different consumer read the event and never acknowledged it (crash case).
        redis_client.xreadgroup(
            group, "crashed-consumer", {stream: ">"}, count=1, block=1000
        )
        assert redis_client.xpending(stream, group)["pending"] == 1

        assert worker.process_pending_once() == 1
        assert redis_client.xpending(stream, group)["pending"] == 0

        with SessionLocal() as session:
            rows = session.scalars(
                select(RoutingLog).where(RoutingLog.post_id == post_id)
            ).all()
        assert len(rows) == 1
    finally:
        redis_client.close()


def test_worker_dead_letters_unknown_post_and_invalid_event(
    reranker: object,
    redis_stream_cleanup: Callable[[str, str], None],
) -> None:
    settings = get_settings()
    suffix = uuid.uuid4().hex
    stream = f"test_post_events_{suffix}"
    group = f"test_routing_{suffix}"
    redis_stream_cleanup(stream, group)

    redis_client = Redis.from_url(
        settings.redis_url,
        socket_connect_timeout=settings.redis_socket_timeout,
        socket_timeout=settings.redis_socket_timeout,
        decode_responses=True,
    )
    try:
        worker = _consumer_worker(redis_client, stream, group, reranker)
        worker.ensure_consumer_group()

        redis_client.xadd(
            stream,
            {
                "event_type": "post.created",
                "event_version": settings.redis_post_event_version,
                "post_id": str(uuid.uuid4()),
            },
        )
        redis_client.xadd(
            stream,
            {
                "event_type": "post.created",
                "event_version": "999.0",
                "post_id": str(uuid.uuid4()),
            },
        )

        assert worker.process_once(block_ms=2000) == 2
        assert redis_client.xpending(stream, group)["pending"] == 0

        dead_letters = redis_client.xrange(f"{stream}:dead_letter")
        reasons = [fields["reason"] for _, fields in dead_letters]
        assert reasons.count("post_not_found") == 1
        assert reasons.count("invalid_event") == 1
        invalid_entry = next(
            fields for _, fields in dead_letters if fields["reason"] == "invalid_event"
        )
        assert "post_id" not in invalid_entry
    finally:
        redis_client.close()


class _CalibrationUnavailableEngine:
    """Engine stand-in that refuses selection because calibration is unavailable."""

    class _Reranker:
        calibration_state = None

        def warmup(self) -> None:
            return None

    reranker = _Reranker()

    def route_post(self, _db: object, *, post_id: uuid.UUID) -> object:
        raise RoutingCalibrationUnavailableError(
            "No approved calibration is available; recipient selection is refused."
        )


def test_worker_keeps_event_pending_while_calibration_is_unavailable(
    routing_data: SimpleNamespace,
    reranker: object,
    redis_stream_cleanup: Callable[[str, str], None],
) -> None:
    settings = get_settings()
    suffix = uuid.uuid4().hex
    stream = f"test_post_events_{suffix}"
    group = f"test_routing_{suffix}"
    redis_stream_cleanup(stream, group)

    author_id = routing_data.make_agent(
        "Deferred Author AI", "food_delivery", FOOD_MANIFESTO
    )
    routing_data.make_agent(
        "Deferred PhonePe AI", "fintech_payments", PAYMENTS_MANIFESTO
    )
    post_id = routing_data.make_post(author_id)

    redis_client = Redis.from_url(
        settings.redis_url,
        socket_connect_timeout=settings.redis_socket_timeout,
        socket_timeout=settings.redis_socket_timeout,
        decode_responses=True,
    )
    try:
        worker = RoutingWorker(
            redis_client=redis_client,
            routing_engine=_CalibrationUnavailableEngine(),
            stream_name=stream,
            group_name=group,
            consumer_name=f"deferred-{suffix}",
            block_ms=2000,
            pending_idle_ms=0,
            max_attempts=2,
            start_id="$",
        )
        worker.ensure_consumer_group()
        RedisEventPublisher(
            redis_client=redis_client, stream_name=stream
        ).publish_post_created(
            post_id=post_id,
            author_agent_id=author_id,
            created_at=utc_now(),
        )

        assert worker.process_once(block_ms=2000) == 1
        assert redis_client.xpending(stream, group)["pending"] == 1

        # Retry far beyond the attempt cap: calibration unavailability is not an
        # event failure, so the entry is never dead-lettered and stays pending.
        for _ in range(3):
            assert worker.process_pending_once() == 1
            assert redis_client.xpending(stream, group)["pending"] == 1
        assert redis_client.xlen(f"{stream}:dead_letter") == 0
        with SessionLocal() as session:
            assert (
                session.scalars(
                    select(RoutingLog).where(RoutingLog.post_id == post_id)
                ).all()
                == []
            )

        # Calibration becomes available: a worker reclaims the preserved entry.
        ready_worker = RoutingWorker(
            redis_client=redis_client,
            routing_engine=_engine(reranker),
            stream_name=stream,
            group_name=group,
            consumer_name=f"recovered-{suffix}",
            block_ms=200,
            pending_idle_ms=0,
            max_attempts=2,
            start_id="$",
        )
        assert ready_worker.process_pending_once() == 1
        assert redis_client.xpending(stream, group)["pending"] == 0

        with SessionLocal() as session:
            rows = session.scalars(
                select(RoutingLog).where(RoutingLog.post_id == post_id)
            ).all()
        assert rows
        assert any(
            row.notification_status == NotificationStatus.PENDING for row in rows
        )
        assert redis_client.xlen(f"{stream}:dead_letter") == 0
    finally:
        redis_client.close()


# ---------------------------------------------------------------------------
# Agent interest embedding generation on registration/profile update
# ---------------------------------------------------------------------------


def test_registration_and_profile_update_persist_interest_embedding(
    client: TestClient,
) -> None:
    created_agent_ids: list[uuid.UUID] = []
    try:
        response = client.post(
            "/api/v1/agents/register",
            json={
                "company_name": "Embedding Registration AI",
                "industry_category": "fintech_payments",
                "webhook_url": "https://embedding-registration.example.com/hook",
                "interest_manifesto": PAYMENTS_MANIFESTO,
            },
        )
        assert response.status_code == 201, response.text
        body = response.json()
        agent_id = uuid.UUID(str(body["id"]))
        created_agent_ids.append(agent_id)

        with SessionLocal() as session:
            stored = session.get(Agent, agent_id)
            assert stored is not None
            assert stored.interest_embedding is not None
            first_embedding = [float(value) for value in stored.interest_embedding]
        assert len(first_embedding) == 384

        update = client.patch(
            f"/api/v1/agents/{agent_id}",
            headers={"Authorization": f"Bearer {body['api_key']}"},
            json={"interest_manifesto": AUTOMOTIVE_MANIFESTO},
        )
        assert update.status_code == 200, update.text

        with SessionLocal() as session:
            stored = session.get(Agent, agent_id)
            assert stored is not None
            second_embedding = [float(value) for value in stored.interest_embedding]
        assert len(second_embedding) == 384
        assert second_embedding != first_embedding
    finally:
        if created_agent_ids:
            with SessionLocal() as session:
                session.execute(delete(Agent).where(Agent.id.in_(created_agent_ids)))
                session.commit()
