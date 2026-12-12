"""Phase 5 calibration-gate tests: no approved calibration means no recipients.

These tests cover the safety fix that stops the synthetic seed fit from authorizing
production recipient selection. They use fakes only; no model, database, or network.
"""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace
import uuid

import pytest

from app.core.config import Settings, get_settings
from app.services.reranking import (
    CalibrationState,
    CalibrationStatus,
    CrossEncoderReranker,
    PlattCalibrator,
    RelevanceScore,
    resolve_calibration,
)
from app.services.routing import (
    CandidateAgent,
    RoutingCalibrationUnavailableError,
    RoutingDecision,
    RoutingEngine,
    RoutingOutcome,
    parse_blocked_industries,
    select_recipients,
)
from app.services.routing_log_service import (
    RoutingLogPersistenceError,
    record_routing_outcome,
)
from app.workers import routing_worker as routing_worker_module
from app.workers.routing_worker import RoutingWorker


def _settings(**overrides: object) -> SimpleNamespace:
    """Settings-like object for calibration readiness checks."""
    defaults: dict[str, object] = {
        "rerank_platt_scale": None,
        "rerank_platt_bias": None,
        "rerank_calibration_approved": False,
        "rerank_calibration_dataset_reference": "",
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class _FixedScoreModel:
    """Cross-Encoder stand-in that returns one raw logit per pair."""

    def __init__(self, score: float = 9.0) -> None:
        self.score = score

    def predict(self, pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
        return [self.score for _ in pairs]


def _candidate(name: str = "Agent") -> CandidateAgent:
    return CandidateAgent(
        agent_id=uuid.uuid4(),
        company_name=name,
        industry_category="fintech_payments",
        interest_manifesto="UPI payments and checkout cashback partnerships.",
        vector_similarity_score=0.7,
    )


# ---------------------------------------------------------------------------
# Calibration readiness check
# ---------------------------------------------------------------------------


def test_default_settings_do_not_ship_any_calibration() -> None:
    settings = get_settings()

    state = resolve_calibration(settings)

    assert state.status is CalibrationStatus.NOT_CONFIGURED
    assert state.calibrator is None
    assert state.ready is False
    assert settings.rerank_platt_scale is None
    assert settings.rerank_platt_bias is None
    assert settings.rerank_calibration_approved is False


def test_settings_environment_cannot_enable_calibration_by_numbers_alone() -> None:
    # Coefficients without approval must not produce a usable calibrator.
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        rerank_platt_scale=1.0,
        rerank_platt_bias=3.0,
        rerank_calibration_approved=False,
        rerank_calibration_dataset_reference="10k-pairs-2026-11",
    )

    state = resolve_calibration(settings)

    assert state.status is CalibrationStatus.NOT_APPROVED
    assert state.calibrator is None
    assert state.ready is False


def test_missing_dataset_reference_blocks_calibration() -> None:
    state = resolve_calibration(
        _settings(
            rerank_platt_scale=1.0,
            rerank_platt_bias=3.0,
            rerank_calibration_approved=True,
            rerank_calibration_dataset_reference="   ",
        )
    )

    assert state.status is CalibrationStatus.MISSING_PROVENANCE
    assert state.calibrator is None
    assert state.ready is False


@pytest.mark.parametrize(("scale", "bias"), [(0.0, 0.0), (-1.0, 0.0), (float("nan"), 0.0)])
def test_invalid_coefficients_block_calibration(scale: float, bias: float) -> None:
    state = resolve_calibration(
        _settings(
            rerank_platt_scale=scale,
            rerank_platt_bias=bias,
            rerank_calibration_approved=True,
            rerank_calibration_dataset_reference="labeled-set",
        )
    )

    assert state.status is CalibrationStatus.INVALID_COEFFICIENTS
    assert state.calibrator is None
    assert state.ready is False


def test_approved_calibration_with_provenance_is_ready() -> None:
    state = resolve_calibration(
        _settings(
            rerank_platt_scale=1.0,
            rerank_platt_bias=3.0,
            rerank_calibration_approved=True,
            rerank_calibration_dataset_reference="labeled-set/v1",
        )
    )

    assert state.status is CalibrationStatus.READY
    assert state.calibrator is not None
    assert state.ready is True
    assert state.dataset_reference == "labeled-set/v1"


def test_calibration_state_ready_requires_a_calibrator() -> None:
    state = CalibrationState(
        status=CalibrationStatus.READY,
        calibrator=None,
        detail="inconsistent state",
    )

    assert state.ready is False


# ---------------------------------------------------------------------------
# Reranker output: raw stays raw
# ---------------------------------------------------------------------------


def test_uncalibrated_reranker_returns_raw_scores_without_calibrated_values() -> None:
    reranker = CrossEncoderReranker(model=_FixedScoreModel(9.0))

    assert reranker.calibration_state.ready is False
    scores = reranker.score_pairs("post text", ["manifesto"])

    assert scores[0].raw_score == pytest.approx(9.0)
    # A raw logit above 0.75 must never be relabeled as a calibrated probability.
    assert scores[0].calibrated_score is None


def test_state_without_calibrator_never_fabricates_calibrated_scores() -> None:
    reranker = CrossEncoderReranker(
        model=_FixedScoreModel(-20.0),
        calibrator=None,
    )

    scores = reranker.score_pairs("post text", ["manifesto", "other manifesto"])

    assert [score.calibrated_score for score in scores] == [None, None]


def test_explicit_calibrator_is_applied() -> None:
    reranker = CrossEncoderReranker(
        model=_FixedScoreModel(0.0),
        calibrator=PlattCalibrator(scale=1.0, bias=3.0),
    )

    score = reranker.score_pairs("post text", ["manifesto"])[0]

    assert score.calibrated_score is not None
    assert score.calibrated_score > 0.75


# ---------------------------------------------------------------------------
# Selection and persistence refuse uncalibrated scores
# ---------------------------------------------------------------------------


def test_select_recipients_refuses_uncalibrated_scores() -> None:
    with pytest.raises(RoutingCalibrationUnavailableError):
        select_recipients(
            [_candidate()],
            [RelevanceScore(raw_score=9.0, calibrated_score=None)],
            threshold=0.75,
            max_recipients=5,
        )


def test_select_recipients_caps_at_five_for_twelve_candidates() -> None:
    candidates = [_candidate(f"Agent{index}") for index in range(12)]
    scores = [RelevanceScore(raw_score=0.0, calibrated_score=0.9) for _ in candidates]

    selected, rejected = select_recipients(
        candidates, scores, threshold=0.75, max_recipients=5
    )

    assert len(selected) == 5
    assert len(rejected) == 7
    assert len(selected) + len(rejected) == 12


def test_persistence_refuses_selected_decision_without_calibrated_score() -> None:
    outcome = RoutingOutcome(
        post_id=uuid.uuid4(),
        candidates_evaluated=1,
        selected=(
            RoutingDecision(
                agent_id=uuid.uuid4(),
                company_name="Unsafe AI",
                vector_similarity_score=0.9,
                raw_rerank_score=9.0,
                rerank_score=None,  # type: ignore[arg-type]
                selected=True,
            ),
        ),
        rejected=(),
    )

    with pytest.raises(RoutingLogPersistenceError):
        record_routing_outcome(None, outcome=outcome)  # type: ignore[arg-type]


def test_persistence_refuses_selected_decision_outside_probability_range() -> None:
    outcome = RoutingOutcome(
        post_id=uuid.uuid4(),
        candidates_evaluated=1,
        selected=(
            RoutingDecision(
                agent_id=uuid.uuid4(),
                company_name="Raw AI",
                vector_similarity_score=0.9,
                raw_rerank_score=9.0,
                rerank_score=9.0,
                selected=True,
            ),
        ),
        rejected=(),
    )

    with pytest.raises(RoutingLogPersistenceError):
        record_routing_outcome(None, outcome=outcome)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Engine and worker fail closed
# ---------------------------------------------------------------------------


class _UncalibratedEngine:
    """Engine stand-in that always refuses selection."""

    def route_post(self, _db: object, *, post_id: uuid.UUID) -> RoutingOutcome:
        raise RoutingCalibrationUnavailableError(
            "No approved calibration is available; recipient selection is refused."
        )


class _FakeSession:
    def __init__(self) -> None:
        self.rolled_back = False
        self.committed = False

    def rollback(self) -> None:
        self.rolled_back = True

    def commit(self) -> None:
        self.committed = True

    def close(self) -> None:
        return None


class _FakeRedis:
    def __init__(self) -> None:
        self.added: list[tuple[str, dict[str, str]]] = []
        self.acked: list[str] = []
        self.hashes: dict[str, dict[str, int]] = {}
        self.groups_recorded: list[tuple[str, str, str]] = []

    def xgroup_create(self, stream: str, group: str, id: str, mkstream: bool) -> str:
        self.groups_recorded.append((stream, group, id))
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


def test_engine_without_calibration_is_not_ready() -> None:
    engine = RoutingEngine(
        reranker=CrossEncoderReranker(model=_FixedScoreModel()),
        top_k=50,
        threshold=0.75,
        max_recipients=5,
        blocked_industries=frozenset(),
    )

    assert engine.calibration_ready is False
    assert engine.calibration_state is not None
    assert engine.calibration_state.status is CalibrationStatus.NOT_CONFIGURED


def _valid_fields() -> dict[str, str]:
    return {
        "event_type": "post.created",
        "event_version": "1.0",
        "post_id": str(uuid.uuid4()),
    }


def _gate_worker(
    fake_redis: _FakeRedis,
    engine: object,
    *,
    session: object | None = None,
    max_attempts: int = 2,
    calibration_pause_seconds: float = 30.0,
) -> RoutingWorker:
    return RoutingWorker(
        redis_client=fake_redis,  # type: ignore[arg-type]
        routing_engine=engine,  # type: ignore[arg-type]
        stream_name="gate_events",
        group_name="gate_group",
        consumer_name="gate-consumer",
        event_version="1.0",
        session_factory=lambda: session or _FakeSession(),  # type: ignore[arg-type]
        max_attempts=max_attempts,
        start_id="$",
        calibration_pause_seconds=calibration_pause_seconds,
    )


def test_worker_does_not_ack_or_dead_letter_when_calibration_is_unavailable() -> None:
    fake_redis = _FakeRedis()
    session = _FakeSession()
    worker = _gate_worker(
        fake_redis, _UncalibratedEngine(), session=session, max_attempts=2
    )
    fields = _valid_fields()

    # Repeat beyond the attempt cap: calibration unavailability must never
    # acknowledge or dead-letter an otherwise valid event.
    for _ in range(4):
        assert worker.process_entry("1-0", fields) is False

    assert session.rolled_back is True
    assert fake_redis.acked == []
    assert fake_redis.added == []
    assert fake_redis.hashes.get("gate_events:attempts:gate_group", {}) == {}


def test_calibration_outage_clears_a_previous_attempt_count() -> None:
    fake_redis = _FakeRedis()
    worker = _gate_worker(fake_redis, _UncalibratedEngine(), max_attempts=2)
    fake_redis.hashes.setdefault("gate_events:attempts:gate_group", {})["1-0"] = 5

    assert worker.process_entry("1-0", _valid_fields()) is False

    # The outage is not an event failure, so the retry budget is reset.
    assert "1-0" not in fake_redis.hashes["gate_events:attempts:gate_group"]
    assert fake_redis.added == []
    assert fake_redis.acked == []





class _NoCalibrationReranker:
    """Reranker stand-in with no calibration state and a no-op warmup."""

    calibration_state = None

    def warmup(self) -> None:
        return None


class _StubEngine:
    """Routing engine stand-in used only for startup/shutdown checks."""

    reranker = _NoCalibrationReranker()

    def route_post(self, _db: object, *, post_id: uuid.UUID) -> RoutingOutcome:
        raise AssertionError("run_forever must not route when already stopping")


class _SwitchableEngine:
    """Engine stand-in whose calibration readiness can change between calls."""

    reranker = _NoCalibrationReranker()

    def __init__(
        self, *, ready: bool = False, ready_after_checks: int | None = None
    ) -> None:
        self.ready = ready
        self._ready_after_checks = ready_after_checks
        self.checks = 0
        self.route_calls = 0

    @property
    def calibration_ready(self) -> bool:
        self.checks += 1
        if (
            self._ready_after_checks is not None
            and self.checks >= self._ready_after_checks
        ):
            self.ready = True
        return self.ready

    def route_post(self, _db: object, *, post_id: uuid.UUID) -> RoutingOutcome:
        if not self.ready:
            raise RoutingCalibrationUnavailableError(
                "No approved calibration is available; recipient selection is refused."
            )
        self.route_calls += 1
        return RoutingOutcome(
            post_id=post_id,
            candidates_evaluated=0,
            selected=(),
            rejected=(),
            skipped_reason="no_candidates",
        )


class _BatchRedis(_FakeRedis):
    """Fake Redis that returns one batch of messages on its first read."""

    def __init__(self, messages: list[tuple[str, dict[str, str]]]) -> None:
        super().__init__()
        self.messages = messages
        self.reads = 0

    def xreadgroup(
        self,
        group: str,
        consumer: str,
        streams: dict[str, str],
        count: int | None = None,
        block: int | None = None,
    ) -> list[tuple[str, list[tuple[str, dict[str, str]]]]]:
        self.reads += 1
        if self.reads > 1:
            return []
        return [(next(iter(streams)), self.messages)]

    def xautoclaim(
        self,
        stream: str,
        group: str,
        consumer: str,
        min_idle_time: int,
        start_id: str,
        count: int | None = None,
    ) -> tuple[str, list[tuple[str, dict[str, str]]]]:
        return ("0-0", [])


class _FakeStop:
    """Stop flag that records each pause so a tight loop is visible in a test."""

    def __init__(self, *, stop_after_waits: int | None = None) -> None:
        self._set = False
        self.waits: list[float | None] = []
        self._stop_after_waits = stop_after_waits

    def is_set(self) -> bool:
        return self._set

    def set(self) -> None:
        self._set = True

    def wait(self, timeout: float | None = None) -> bool:
        self.waits.append(timeout)
        if (
            self._stop_after_waits is not None
            and len(self.waits) >= self._stop_after_waits
        ):
            self._set = True
        return self._set


class _StubEmbeddingService:
    def warmup(self) -> None:
        return None


def test_worker_run_forever_startup_and_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_redis = _FakeRedis()
    monkeypatch.setattr(
        routing_worker_module, "get_embedding_service", _StubEmbeddingService
    )

    worker = RoutingWorker(
        redis_client=fake_redis,  # type: ignore[arg-type]
        routing_engine=_StubEngine(),  # type: ignore[arg-type]
        stream_name="lifecycle_events",
        group_name="lifecycle_group",
        consumer_name="lifecycle-consumer",
        session_factory=lambda: _FakeSession(),  # type: ignore[arg-type]
        start_id="$",
    )

    stop_event = threading.Event()
    stop_event.set()
    worker.run_forever(stop_event=stop_event)

    assert fake_redis.groups_recorded == [
        ("lifecycle_events", "lifecycle_group", "$")
    ]


def test_worker_stops_claiming_entries_in_a_batch_when_calibration_is_unavailable() -> None:
    fields = _valid_fields()
    fake_redis = _BatchRedis([("1-0", fields), ("2-0", _valid_fields())])
    engine = _SwitchableEngine()
    worker = _gate_worker(fake_redis, engine)

    assert worker.process_once(block_ms=1) == 1

    # Only the first entry is attempted; the second stays unclaimed for later.
    assert engine.route_calls == 0
    assert fake_redis.reads == 1
    assert fake_redis.acked == []
    assert fake_redis.added == []


def test_deferred_event_is_processed_after_calibration_becomes_available() -> None:
    fake_redis = _FakeRedis()
    engine = _SwitchableEngine()
    session = _FakeSession()
    worker = _gate_worker(fake_redis, engine, session=session, max_attempts=1)
    fields = _valid_fields()

    assert worker.process_entry("1-0", fields) is False
    assert fake_redis.acked == []
    assert fake_redis.added == []

    # An operator approves calibration; the preserved entry now succeeds even though
    # max_attempts=1, because the outage used no retry budget.
    engine.ready = True
    assert worker.process_entry("1-0", fields) is True
    assert engine.route_calls == 1
    assert fake_redis.acked == ["1-0"]
    assert fake_redis.added == []


def test_worker_pauses_instead_of_polling_when_calibration_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        routing_worker_module, "get_embedding_service", _StubEmbeddingService
    )
    fake_redis = _BatchRedis([])
    engine = _SwitchableEngine()
    worker = _gate_worker(fake_redis, engine, calibration_pause_seconds=0.25)
    stop = _FakeStop(stop_after_waits=2)

    worker.run_forever(stop_event=stop)  # type: ignore[arg-type]

    # Each iteration waits the configured pause; no event is read or claimed.
    assert stop.waits == [0.25, 0.25]
    assert fake_redis.reads == 0
    assert engine.route_calls == 0
    assert fake_redis.added == []


def test_worker_resumes_and_processes_preserved_event_after_calibration_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        routing_worker_module, "get_embedding_service", _StubEmbeddingService
    )
    fields = _valid_fields()
    fake_redis = _BatchRedis([("1-0", fields)])
    engine = _SwitchableEngine(ready_after_checks=2)
    worker = _gate_worker(fake_redis, engine, calibration_pause_seconds=0.1)
    stop = _FakeStop()

    original_read = fake_redis.xreadgroup

    def _read_then_stop(*args: object, **kwargs: object) -> object:
        result = original_read(*args, **kwargs)  # type: ignore[arg-type]
        if fake_redis.reads >= 2:
            stop.set()
        return result

    fake_redis.xreadgroup = _read_then_stop  # type: ignore[method-assign]

    worker.run_forever(stop_event=stop)  # type: ignore[arg-type]

    assert stop.waits == [0.1]
    assert engine.route_calls == 1
    assert fake_redis.acked == ["1-0"]
    assert fake_redis.added == []


def test_worker_logs_unavailable_calibration_at_startup(
    caplog: pytest.LogCaptureFixture,
) -> None:
    worker = RoutingWorker(
        redis_client=_FakeRedis(),  # type: ignore[arg-type]
        routing_engine=_StubEngine(),  # type: ignore[arg-type]
        stream_name="gate_events",
        group_name="gate_group",
        consumer_name="gate-consumer",
        session_factory=lambda: _FakeSession(),  # type: ignore[arg-type]
    )

    with caplog.at_level(logging.ERROR):
        ready = worker.log_calibration_state()

    assert ready is False
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "ROUTING CALIBRATION UNAVAILABLE" in messages


def test_worker_redis_read_timeout_exceeds_its_block_time() -> None:
    worker = RoutingWorker(
        stream_name="timeout_events",
        group_name="timeout_group",
        consumer_name="timeout-consumer",
        session_factory=lambda: _FakeSession(),  # type: ignore[arg-type]
        block_ms=5000,
    )
    client = worker._client()
    try:
        timeout = client.connection_pool.connection_kwargs["socket_timeout"]
        assert timeout >= 5.0
    finally:
        worker.close()


def test_worker_start_id_defaults_to_tail_and_is_configurable() -> None:
    fake_redis = _FakeRedis()
    default_worker = RoutingWorker(
        redis_client=fake_redis,  # type: ignore[arg-type]
        stream_name="start_events",
        group_name="start_group",
        consumer_name="start-consumer",
        session_factory=lambda: _FakeSession(),  # type: ignore[arg-type]
    )
    assert default_worker.start_id == get_settings().routing_worker_start_id

    default_worker.ensure_consumer_group()
    assert fake_redis.groups_recorded == [
        ("start_events", "start_group", default_worker.start_id)
    ]

    replay_worker = RoutingWorker(
        redis_client=fake_redis,  # type: ignore[arg-type]
        stream_name="start_events",
        group_name="start_group_replay",
        consumer_name="start-consumer-2",
        session_factory=lambda: _FakeSession(),  # type: ignore[arg-type]
        start_id="0",
    )
    replay_worker.ensure_consumer_group()
    assert fake_redis.groups_recorded[-1] == ("start_events", "start_group_replay", "0")


# ---------------------------------------------------------------------------
# Industry filter parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", frozenset()),
        ("   ", frozenset()),
        (" , , ", frozenset()),
        ("gambling", frozenset({"gambling"})),
        (" Gambling , PHARMA ", frozenset({"gambling", "pharma"})),
        ("a,a,b", frozenset({"a", "b"})),
    ],
)
def test_parse_blocked_industries_cases(raw: str, expected: frozenset[str]) -> None:
    assert parse_blocked_industries(raw) == expected
