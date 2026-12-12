"""Phase 5 unit tests for routing selection logic, config parsing, and the worker."""

from __future__ import annotations

import uuid

import pytest

from app.services.reranking import RelevanceScore
from app.services.routing import (
    CandidateAgent,
    RoutingConfigurationError,
    RoutingEngine,
    parse_blocked_industries,
    select_recipients,
)
from app.workers.routing_worker import RoutingWorker


def _candidate(name: str = "Agent") -> CandidateAgent:
    return CandidateAgent(
        agent_id=uuid.uuid4(),
        company_name=name,
        industry_category="fintech_payments",
        interest_manifesto="UPI payments and checkout cashback partnerships.",
        vector_similarity_score=0.7,
    )


def _score(raw: float, calibrated: float) -> RelevanceScore:
    return RelevanceScore(raw_score=raw, calibrated_score=calibrated)


class _FakeRedis:
    """In-memory Redis stand-in for worker unit tests."""

    def __init__(self) -> None:
        self.added: list[tuple[str, dict[str, str]]] = []
        self.acked: list[str] = []
        self.hashes: dict[str, dict[str, int]] = {}
        self.groups: list[tuple[str, str, str]] = []

    def xgroup_create(self, stream: str, group: str, id: str, mkstream: bool) -> str:
        self.groups.append((stream, group, id))
        return "OK"

    def xadd(self, stream: str, payload: dict[str, str]) -> str:
        self.added.append((stream, payload))
        return "1-0"

    def xack(self, stream: str, group: str, entry_id: str) -> int:
        self.acked.append(entry_id)
        return 1

    def hincrby(self, key: str, field: str, amount: int) -> int:
        bucket = self.hashes.setdefault(key, {})
        bucket[field] = bucket.get(field, 0) + amount
        return bucket[field]

    def hdel(self, key: str, field: str) -> int:
        return self.hashes.get(key, {}).pop(field, 0)

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------


def test_parse_blocked_industries_normalizes_and_skips_empty_values() -> None:
    assert parse_blocked_industries("") == frozenset()
    assert parse_blocked_industries(" Real_Estate , pharma,,") == frozenset(
        {"real_estate", "pharma"}
    )
    assert parse_blocked_industries("   ,  ,") == frozenset()


def test_parse_blocked_industries_rejects_non_string() -> None:
    with pytest.raises(RoutingConfigurationError):
        parse_blocked_industries(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Threshold and recipient-cap selection
# ---------------------------------------------------------------------------


def test_select_recipients_uses_calibrated_score_not_raw_logit() -> None:
    candidates = [_candidate("RawHigh"), _candidate("CalibratedHigh")]
    # Raw logit 9.0 would pass 0.75, but its calibrated score is 0.2.
    scores = [_score(9.0, 0.2), _score(-2.0, 0.80)]

    selected, rejected = select_recipients(
        candidates, scores, threshold=0.75, max_recipients=5
    )

    assert [decision.company_name for decision in selected] == ["CalibratedHigh"]
    assert [decision.company_name for decision in rejected] == ["RawHigh"]
    assert all(decision.selected for decision in selected)
    assert all(not decision.selected for decision in rejected)


def test_select_recipients_orders_by_calibrated_score_and_caps_recipients() -> None:
    candidates = [_candidate(f"Agent{index}") for index in range(7)]
    scores = [
        _score(0.0, value) for value in (0.80, 0.95, 0.91, 0.76, 0.99, 0.88, 0.77)
    ]

    selected, rejected = select_recipients(
        candidates, scores, threshold=0.75, max_recipients=5
    )

    assert len(selected) == 5
    assert [decision.rerank_score for decision in selected] == [0.99, 0.95, 0.91, 0.88, 0.80]
    assert [decision.rerank_score for decision in rejected] == [0.77, 0.76]
    # Every scored candidate is accounted for exactly once.
    assert {decision.agent_id for decision in selected + rejected} == {
        candidate.agent_id for candidate in candidates
    }


def test_select_recipients_allows_zero_matches() -> None:
    selected, rejected = select_recipients(
        [_candidate(), _candidate()],
        [_score(5.0, 0.70), _score(1.0, 0.10)],
        threshold=0.75,
        max_recipients=5,
    )

    assert selected == ()
    assert len(rejected) == 2


def test_select_recipients_threshold_is_inclusive() -> None:
    selected, rejected = select_recipients(
        [_candidate()], [_score(0.0, 0.75)], threshold=0.75, max_recipients=5
    )

    assert len(selected) == 1
    assert rejected == ()


def test_select_recipients_ignores_duplicate_candidate_ids() -> None:
    duplicate = _candidate("Duplicate")
    selected, rejected = select_recipients(
        [duplicate, duplicate],
        [_score(0.0, 0.9), _score(0.0, 0.95)],
        threshold=0.75,
        max_recipients=5,
    )

    assert len(selected) + len(rejected) == 1


@pytest.mark.parametrize(
    ("candidates_len", "scores_len", "threshold", "max_recipients"),
    [
        (1, 2, 0.75, 5),
        (1, 1, -0.1, 5),
        (1, 1, 1.1, 5),
        (1, 1, 0.75, 0),
    ],
)
def test_select_recipients_rejects_invalid_arguments(
    candidates_len: int,
    scores_len: int,
    threshold: float,
    max_recipients: int,
) -> None:
    with pytest.raises(RoutingConfigurationError):
        select_recipients(
            [_candidate() for _ in range(candidates_len)],
            [_score(0.0, 0.9) for _ in range(scores_len)],
            threshold=threshold,
            max_recipients=max_recipients,
        )


def test_engine_rejects_invalid_configuration() -> None:
    from app.services.reranking import CrossEncoderReranker

    class _NoopModel:
        def predict(self, pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
            return [0.0 for _ in pairs]

    reranker = CrossEncoderReranker(model=_NoopModel())
    engine = RoutingEngine(
        reranker=reranker,
        top_k=50,
        threshold=0.75,
        max_recipients=5,
        blocked_industries=frozenset(),
    )

    assert engine.top_k == 50
    assert engine.max_recipients == 5
    assert engine.blocked_industries == frozenset()

    with pytest.raises(RoutingConfigurationError):
        RoutingEngine(reranker=reranker, threshold=1.5)


# ---------------------------------------------------------------------------
# Routing worker event handling (no database, no network)
# ---------------------------------------------------------------------------


def _worker(fake_redis: _FakeRedis) -> RoutingWorker:
    return RoutingWorker(
        redis_client=fake_redis,  # type: ignore[arg-type]
        stream_name="test_events",
        group_name="test_group",
        consumer_name="test-consumer",
        event_version="1.0",
        session_factory=lambda: None,  # type: ignore[arg-type]
        routing_engine=None,
        max_attempts=3,
        start_id="$",
    )


def test_worker_parses_only_valid_versioned_post_created_events() -> None:
    worker = _worker(_FakeRedis())
    post_id = uuid.uuid4()

    valid = {
        "event_type": "post.created",
        "event_version": "1.0",
        "post_id": str(post_id),
    }
    assert worker._parse_event(valid) == post_id
    assert worker._parse_event({**valid, "event_version": "2.0"}) is None
    assert worker._parse_event({**valid, "event_type": "post.deleted"}) is None
    assert worker._parse_event({**valid, "post_id": "not-a-uuid"}) is None
    assert worker._parse_event({}) is None


def test_worker_dead_letters_and_acks_malformed_events() -> None:
    redis = _FakeRedis()
    worker = _worker(redis)

    acknowledged = worker.process_entry("1-0", {"event_type": "post.created"})

    assert acknowledged is True
    assert redis.acked == ["1-0"]
    assert len(redis.added) == 1
    stream, payload = redis.added[0]
    assert stream == "test_events:dead_letter"
    assert payload["reason"] == "invalid_event"
    assert "post_id" not in payload


def test_worker_counts_failed_attempts_then_dead_letters() -> None:
    redis = _FakeRedis()
    worker = _worker(redis)

    assert worker._handle_failure("2-0", "RoutingQueryError", "abc") is False
    assert worker._handle_failure("2-0", "RoutingQueryError", "abc") is False
    assert redis.acked == []
    assert redis.hashes["test_events:attempts:test_group"]["2-0"] == 2

    assert worker._handle_failure("2-0", "RoutingQueryError", "abc") is False
    assert redis.acked == ["2-0"]
    assert redis.added[0][1]["reason"] == "RoutingQueryError"

    assert worker.consumer_name == "test-consumer"
