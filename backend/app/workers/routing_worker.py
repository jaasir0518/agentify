"""Redis Streams consumer that routes new posts to relevant agents.

Consumer semantics:
- Reads ``post.created`` events from ``post_events`` with consumer group
  ``routing_workers`` (``REDIS_ROUTING_CONSUMER_GROUP``).
- The group is created once, at ``ROUTING_WORKER_START_ID`` (default ``$`` = tail).
  Redis Streams never deliver entries that existed before group creation, so a ``$``
  deployment routes only new posts. Set ``ROUTING_WORKER_START_ID=0`` to replay the
  full stream. The setting applies only when the group is first created.
- ``XACK`` only after routing decisions are committed to PostgreSQL.
- A failed run leaves the message pending; ``XAUTOCLAIM`` recovers it after
  ``ROUTING_WORKER_PENDING_IDLE_MS``.
- Attempts are counted per stream entry in a Redis hash. After
  ``ROUTING_WORKER_MAX_ATTEMPTS`` the event moves to ``<stream>:dead_letter`` and is
  acknowledged so a poison message cannot loop forever.
- Missing posts and malformed events are permanent failures (acknowledged once).
- ``RoutingCalibrationUnavailableError`` is a global readiness condition, not an event
  failure. The entry stays pending: it is never acknowledged, never dead-lettered, and
  it does not consume its attempt budget. The worker pauses
  ``ROUTING_WORKER_CALIBRATION_PAUSE_SECONDS`` (default 30) before it checks calibration
  again, and resumes normally once calibration is approved. Preserved entries are then
  reclaimed by ``XAUTOCLAIM`` and processed.
- Webhook delivery is Phase 6 and is not implemented here. Selected recipients are
  stored as ``PENDING`` in ``routing_logs``.

Run:
    python -m app.workers.routing_worker
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import logging
import os
import signal
import socket
import threading
import time
import uuid

from redis import Redis
from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.connection import SessionLocal
from app.services.embedding import get_embedding_service
from app.services.event_publisher import POST_CREATED_EVENT_TYPE
from app.services.reranking import get_reranker
from app.services.routing import (
    RoutingCalibrationUnavailableError,
    RoutingEngine,
    RoutingError,
    RoutingPostNotFoundError,
    get_routing_engine,
)
from app.services.routing_log_service import (
    RoutingLogPersistenceError,
    record_routing_outcome,
)

logger = logging.getLogger(__name__)

DEAD_LETTER_SUFFIX = ":dead_letter"
ATTEMPTS_KEY_SUFFIX = ":attempts"

# Backoff after a Redis error so a down instance is not hammered.
_REDIS_RETRY_BACKOFF_SECONDS = 2.0


class RoutingWorkerError(Exception):
    """Base exception for routing worker configuration or startup failures."""


class RoutingWorker:
    """Consumer-group worker for the routing pipeline."""

    def __init__(
        self,
        *,
        redis_client: Redis | None = None,
        redis_url: str | None = None,
        session_factory: Callable[[], Session] = SessionLocal,
        routing_engine: RoutingEngine | None = None,
        stream_name: str | None = None,
        group_name: str | None = None,
        consumer_name: str | None = None,
        event_version: str | None = None,
        batch_size: int | None = None,
        block_ms: int | None = None,
        pending_idle_ms: int | None = None,
        max_attempts: int | None = None,
        start_id: str | None = None,
        calibration_pause_seconds: float | None = None,
    ) -> None:
        settings = get_settings()

        resolved_stream = (
            settings.redis_post_events_stream if stream_name is None else stream_name
        )
        resolved_group = (
            settings.redis_routing_consumer_group
            if group_name is None
            else group_name
        )
        resolved_version = (
            settings.redis_post_event_version if event_version is None else event_version
        )
        resolved_batch = (
            settings.routing_worker_batch_size if batch_size is None else batch_size
        )
        resolved_block = (
            settings.routing_worker_block_ms if block_ms is None else block_ms
        )
        resolved_idle = (
            settings.routing_worker_pending_idle_ms
            if pending_idle_ms is None
            else pending_idle_ms
        )
        resolved_attempts = (
            settings.routing_worker_max_attempts
            if max_attempts is None
            else max_attempts
        )
        resolved_start_id = (
            settings.routing_worker_start_id if start_id is None else start_id
        )
        resolved_pause = (
            settings.routing_worker_calibration_pause_seconds
            if calibration_pause_seconds is None
            else calibration_pause_seconds
        )

        for label, value in (
            ("stream_name", resolved_stream),
            ("group_name", resolved_group),
            ("event_version", resolved_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise RoutingWorkerError(f"{label} must be a non-empty string.")
        if not isinstance(resolved_start_id, str) or not resolved_start_id.strip():
            raise RoutingWorkerError("start_id must be a non-empty string.")
        if (
            isinstance(resolved_pause, bool)
            or not isinstance(resolved_pause, (int, float))
            or float(resolved_pause) <= 0.0
        ):
            raise RoutingWorkerError(
                "calibration_pause_seconds must be a positive number."
            )

        self.stream_name: str = resolved_stream.strip()
        self.group_name: str = resolved_group.strip()
        self.event_version: str = resolved_version.strip()
        self.batch_size: int = int(resolved_batch)
        self.block_ms: int = int(resolved_block)
        self.pending_idle_ms: int = int(resolved_idle)
        self.max_attempts: int = int(resolved_attempts)
        self.start_id: str = resolved_start_id.strip()
        self.calibration_pause_seconds: float = float(resolved_pause)
        self.consumer_name: str = consumer_name or (
            f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        )
        self.dead_letter_stream: str = f"{self.stream_name}{DEAD_LETTER_SUFFIX}"
        self.attempts_key: str = f"{self.stream_name}{ATTEMPTS_KEY_SUFFIX}:{self.group_name}"

        self._session_factory = session_factory
        self._engine = routing_engine
        self._redis_url = settings.redis_url if redis_url is None else redis_url
        self._redis: Redis | None = redis_client
        self._owns_client = redis_client is None
        self._group_ready = False
        # Set when an entry was preserved because calibration is unavailable.
        self._calibration_deferred = False
        # Rate-limit the pause log to once per calibration outage.
        self._calibration_wait_logged = False

    @property
    def engine(self) -> RoutingEngine:
        """Return the routing engine, creating the process singleton on first use."""
        if self._engine is None:
            self._engine = get_routing_engine()
        return self._engine

    def _client(self) -> Redis:
        """Lazily construct the Redis client used by this worker."""
        if self._redis is None:
            settings = get_settings()
            # A blocking XREADGROUP waits up to ``block_ms``. The read timeout must be
            # longer than that or every quiet poll raises TimeoutError instead of
            # returning an empty result.
            read_timeout = max(
                settings.redis_socket_timeout,
                self.block_ms / 1000.0 + 1.0,
            )
            self._redis = Redis.from_url(
                self._redis_url,
                socket_connect_timeout=settings.redis_socket_timeout,
                socket_timeout=read_timeout,
                decode_responses=True,
            )
            self._owns_client = True
        return self._redis

    def close(self) -> None:
        """Close the managed Redis client."""
        if self._owns_client and self._redis is not None:
            try:
                self._redis.close()
            except (RedisError, OSError) as exc:
                logger.warning(
                    "Routing worker Redis close failed: %s", exc.__class__.__name__
                )
            finally:
                self._redis = None

    def log_calibration_state(self) -> bool:
        """Log whether approved calibration is available; return its readiness.

        Routing refuses to select recipients without an approved calibration, so an
        operator must see this at worker startup instead of only at the first event.
        """
        state = getattr(self.engine.reranker, "calibration_state", None)
        if state is not None and state.ready:
            logger.info(
                "Routing calibration ready status=ready dataset=%s",
                state.dataset_reference or "unspecified",
            )
            return True

        status = getattr(state, "status", None)
        detail = getattr(state, "detail", "reranker exposes no calibration state")
        logger.error(
            "ROUTING CALIBRATION UNAVAILABLE status=%s detail=%s: routing will "
            "select no recipients until an approved calibration is configured; "
            "post events stay pending",
            getattr(status, "value", "unknown"),
            detail,
        )
        return False

    @property
    def calibration_ready(self) -> bool:
        """Return True only when recipient selection may use a calibrated score."""
        engine = self.engine
        ready = getattr(engine, "calibration_ready", None)
        if ready is not None:
            return bool(ready)
        state = getattr(getattr(engine, "reranker", None), "calibration_state", None)
        return bool(getattr(state, "ready", False))

    def _log_calibration_wait(self) -> None:
        """Log a calibration pause once per outage, without leaking configuration."""
        if self._calibration_wait_logged:
            return
        self._calibration_wait_logged = True
        state = getattr(getattr(self.engine, "reranker", None), "calibration_state", None)
        status = getattr(getattr(state, "status", None), "value", "unknown")
        logger.error(
            "ROUTING CALIBRATION UNAVAILABLE status=%s action=pause "
            "pause_seconds=%s: no post event is claimed, acknowledged, or "
            "dead-lettered while calibration is unavailable",
            status,
            self.calibration_pause_seconds,
        )

    def _note_calibration_unavailable(self, entry_id: str) -> None:
        """Preserve a valid entry: no ack, no dead-letter, no attempt budget used."""
        self._calibration_deferred = True
        # An outage is not an event failure, so a long pause must not push a valid
        # event toward the dead-letter cap it may already be close to.
        self._client().hdel(self.attempts_key, entry_id)

    def _wait_for_calibration(self, stop: threading.Event) -> bool:
        """Pause before re-checking calibration. Return True when the worker must stop."""
        self._log_calibration_wait()
        return stop.wait(self.calibration_pause_seconds)

    def _resume_after_calibration(self) -> None:
        """Clear pause state once calibration is usable again."""
        if self._calibration_wait_logged or self._calibration_deferred:
            logger.info(
                "Routing calibration available again: resuming, pending entries "
                "will be reclaimed"
            )
        self._calibration_wait_logged = False
        self._calibration_deferred = False

    def ensure_consumer_group(self) -> None:
        """Create the consumer group at the configured start id if it is missing."""
        if self._group_ready:
            return
        try:
            self._client().xgroup_create(
                self.stream_name,
                self.group_name,
                id=self.start_id,
                mkstream=True,
            )
            logger.info(
                "Created routing consumer group stream=%s group=%s start_id=%s",
                self.stream_name,
                self.group_name,
                self.start_id,
            )
        except RedisError as exc:
            # BUSYGROUP means the group already exists; any other error is fatal here.
            if "BUSYGROUP" not in str(exc):
                logger.error(
                    "Failed to create routing consumer group stream=%s group=%s: %s",
                    self.stream_name,
                    self.group_name,
                    exc.__class__.__name__,
                )
                raise
        self._group_ready = True

    def _parse_event(self, fields: Mapping[str, str]) -> uuid.UUID | None:
        """Validate an event envelope and return its post id, or None if invalid."""
        if not isinstance(fields, Mapping):
            return None
        if fields.get("event_type") != POST_CREATED_EVENT_TYPE:
            return None
        if fields.get("event_version") != self.event_version:
            return None
        raw_post_id = fields.get("post_id")
        if not isinstance(raw_post_id, str):
            return None
        try:
            return uuid.UUID(raw_post_id)
        except (ValueError, TypeError, AttributeError):
            return None

    def _ack(self, entry_id: str) -> None:
        """Acknowledge a processed entry and drop its attempt counter."""
        client = self._client()
        client.xack(self.stream_name, self.group_name, entry_id)
        client.hdel(self.attempts_key, entry_id)

    def _dead_letter(self, entry_id: str, reason: str, post_id: str | None) -> None:
        """Move a permanently failed entry to the dead-letter stream and ack it."""
        client = self._client()
        payload: dict[str, str] = {
            "source_entry_id": entry_id,
            "reason": reason,
            "consumer": self.consumer_name,
        }
        if post_id is not None:
            payload["post_id"] = post_id
        client.xadd(self.dead_letter_stream, payload)
        self._ack(entry_id)
        logger.error(
            "Routing event dead-lettered stream=%s entry_id=%s reason=%s post_id=%s",
            self.stream_name,
            entry_id,
            reason,
            post_id,
        )

    def _handle_failure(
        self,
        entry_id: str,
        reason: str,
        post_id: str | None,
    ) -> bool:
        """Count a failed attempt; dead-letter once the cap is reached."""
        client = self._client()
        attempts = int(client.hincrby(self.attempts_key, entry_id, 1))
        if attempts >= self.max_attempts:
            self._dead_letter(entry_id, reason, post_id)
            return False
        logger.warning(
            "Routing attempt failed entry_id=%s attempt=%s/%s reason=%s",
            entry_id,
            attempts,
            self.max_attempts,
            reason,
        )
        return False

    def process_entry(self, entry_id: str, fields: Mapping[str, str]) -> bool:
        """Route one stream entry. Returns True when it was acknowledged."""
        post_id = self._parse_event(fields)
        if post_id is None:
            self._dead_letter(entry_id, "invalid_event", None)
            return True

        session = self._session_factory()
        try:
            outcome = self.engine.route_post(session, post_id=post_id)
            record_routing_outcome(session, outcome=outcome)
            session.commit()
        except RoutingPostNotFoundError:
            session.rollback()
            # A deleted post can never succeed on retry.
            self._dead_letter(entry_id, "post_not_found", str(post_id))
            return True
        except RoutingCalibrationUnavailableError:
            session.rollback()
            # Global readiness condition, not an event failure: keep the entry pending
            # so it can be processed after calibration is approved.
            self._note_calibration_unavailable(entry_id)
            self._log_calibration_wait()
            logger.error(
                "Routing deferred entry_id=%s post_id=%s reason="
                "RoutingCalibrationUnavailableError action=leave_pending",
                entry_id,
                post_id,
            )
            return False
        except (RoutingError, RoutingLogPersistenceError, SQLAlchemyError) as exc:
            session.rollback()
            logger.error(
                "Routing failed entry_id=%s post_id=%s: %s",
                entry_id,
                post_id,
                exc.__class__.__name__,
            )
            return self._handle_failure(
                entry_id, exc.__class__.__name__, str(post_id)
            )
        finally:
            session.close()

        self._ack(entry_id)
        logger.info(
            "Acknowledged routing event entry_id=%s post_id=%s selected=%s",
            entry_id,
            post_id,
            len(outcome.selected),
        )
        return True

    def process_once(self, *, block_ms: int | None = None) -> int:
        """Read and process one batch of new stream entries; return the count read."""
        self.ensure_consumer_group()
        resolved_block = self.block_ms if block_ms is None else block_ms

        response = self._client().xreadgroup(
            self.group_name,
            self.consumer_name,
            {self.stream_name: ">"},
            count=self.batch_size,
            block=resolved_block,
        )
        if not response:
            return 0

        processed = 0
        for _stream, messages in response:
            for entry_id, fields in messages:
                self.process_entry(entry_id, fields)
                processed += 1
                if self._calibration_deferred:
                    # Every entry would hit the same outage; keep the rest unclaimed
                    # until the pause ends instead of repeating the failure.
                    break
            if self._calibration_deferred:
                break
        return processed

    def process_pending_once(self) -> int:
        """Reclaim and process stale pending entries; return the count reclaimed."""
        self.ensure_consumer_group()
        response = self._client().xautoclaim(
            self.stream_name,
            self.group_name,
            self.consumer_name,
            self.pending_idle_ms,
            start_id="0-0",
            count=self.batch_size,
        )

        if not response or len(response) < 2:
            return 0

        messages = response[1] or []
        processed = 0
        for entry_id, fields in messages:
            if not fields:
                # The entry was deleted from the stream while pending.
                self._ack(entry_id)
                continue
            self.process_entry(entry_id, fields)
            processed += 1
            if self._calibration_deferred:
                break
        if processed:
            logger.info(
                "Reclaimed pending routing entries count=%s group=%s",
                processed,
                self.group_name,
            )
        return processed

    def run_forever(self, *, stop_event: threading.Event | None = None) -> None:
        """Consume events until ``stop_event`` is set or SIGINT/SIGTERM arrives."""
        stop = stop_event or threading.Event()

        logger.info(
            "Starting routing worker stream=%s group=%s consumer=%s",
            self.stream_name,
            self.group_name,
            self.consumer_name,
        )
        # Load models once per process, before the first event, not per request.
        self.engine.reranker.warmup()
        get_embedding_service().warmup()
        self.log_calibration_state()
        self.ensure_consumer_group()

        while not stop.is_set():
            try:
                if not self.calibration_ready:
                    # Do not claim events that cannot be routed. Pending entries stay
                    # pending, so nothing is lost and nothing is dead-lettered.
                    if self._wait_for_calibration(stop):
                        break
                    continue
                self._resume_after_calibration()
                self.process_once()
                self.process_pending_once()
            except RedisError as exc:
                logger.error(
                    "Routing worker Redis error: %s",
                    exc.__class__.__name__,
                )
                if stop.wait(_REDIS_RETRY_BACKOFF_SECONDS):
                    break
            except Exception as exc:  # noqa: BLE001 - worker must not die on one event
                logger.exception(
                    "Routing worker iteration failed: %s", exc.__class__.__name__
                )
                if stop.wait(_REDIS_RETRY_BACKOFF_SECONDS):
                    break

        logger.info("Routing worker stopped consumer=%s", self.consumer_name)


def main() -> int:
    """Run the routing worker in the foreground until interrupted."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    worker = RoutingWorker()
    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: object) -> None:
        logger.info("Received signal=%s, stopping routing worker", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        worker.run_forever(stop_event=stop_event)
    finally:
        worker.close()
        time.sleep(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
