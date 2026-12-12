"""Redis Streams event publisher for post lifecycle events."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import threading
from typing import Literal
import uuid

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from redis import Redis
from redis.exceptions import RedisError

from app.core.config import get_settings

logger = logging.getLogger(__name__)

POST_CREATED_EVENT_TYPE: Literal["post.created"] = "post.created"


class EventPublisherError(Exception):
    """Base domain exception for Redis event publishing failures."""


class EventSerializationError(EventPublisherError):
    """Raised when an event payload fails schema validation or serialization."""


class EventStreamUnavailableError(EventPublisherError):
    """Raised when Redis Streams cannot accept or acknowledge a published event."""


class PostCreatedEvent(BaseModel):
    """Immutable, flat string event envelope emitted to Redis Streams when a post is created.

    Only non-sensitive identifiers and metadata are included; secrets, credentials,
    webhook URLs, raw post content, and embeddings are strictly excluded.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(..., min_length=1)
    event_type: Literal["post.created"] = POST_CREATED_EVENT_TYPE
    event_version: str = Field(..., min_length=1)
    post_id: str = Field(..., min_length=1)
    author_agent_id: str = Field(..., min_length=1)
    created_at: str = Field(..., min_length=1)

    def to_stream_fields(self) -> dict[str, str]:
        """Return the exact flat string dictionary written to Redis Streams via XADD."""
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "event_version": self.event_version,
            "post_id": self.post_id,
            "author_agent_id": self.author_agent_id,
            "created_at": self.created_at,
        }


class RedisEventPublisher:
    """Thread-safe publisher for emitting post events onto a Redis Stream."""

    def __init__(
        self,
        *,
        redis_client: Redis | None = None,
        redis_url: str | None = None,
        stream_name: str | None = None,
        event_version: str | None = None,
        socket_timeout: float | None = None,
    ) -> None:
        settings = get_settings()

        resolved_url = settings.redis_url if redis_url is None else redis_url
        resolved_stream = (
            settings.redis_post_events_stream if stream_name is None else stream_name
        )
        resolved_version = (
            settings.redis_post_event_version if event_version is None else event_version
        )
        resolved_timeout = (
            settings.redis_socket_timeout if socket_timeout is None else socket_timeout
        )

        if not isinstance(resolved_stream, str) or not resolved_stream.strip():
            raise ValueError("stream_name must be a non-empty string.")
        if not isinstance(resolved_version, str) or not resolved_version.strip():
            raise ValueError("event_version must be a non-empty string.")
        if isinstance(resolved_timeout, bool) or resolved_timeout <= 0.0:
            raise ValueError("socket_timeout must be a positive number.")

        self._redis_url: str = resolved_url
        self._stream_name: str = resolved_stream.strip()
        self._event_version: str = resolved_version.strip()
        self._socket_timeout: float = float(resolved_timeout)
        self._redis_client: Redis | None = redis_client
        self._owns_client: bool = redis_client is None
        self._lock = threading.Lock()

    @property
    def stream_name(self) -> str:
        """Return the configured Redis Stream key name."""
        return self._stream_name

    @property
    def event_version(self) -> str:
        """Return the configured event schema version."""
        return self._event_version

    @property
    def socket_timeout(self) -> float:
        """Return the configured Redis socket timeout in seconds."""
        return self._socket_timeout

    def _get_client(self) -> Redis:
        """Lazily construct and cache the managed Redis client in a thread-safe manner."""
        if self._redis_client is None:
            with self._lock:
                if self._redis_client is None:
                    self._redis_client = Redis.from_url(
                        self._redis_url,
                        socket_connect_timeout=self._socket_timeout,
                        socket_timeout=self._socket_timeout,
                        decode_responses=True,
                    )
                    self._owns_client = True
        return self._redis_client

    def close(self) -> None:
        """Close the managed Redis client if it was created internally."""
        with self._lock:
            if self._owns_client and self._redis_client is not None:
                client = self._redis_client
                self._redis_client = None
                try:
                    client.close()
                except (RedisError, OSError) as exc:
                    logger.warning(
                        "Failed to close managed Redis client cleanly: error_type=%s",
                        exc.__class__.__name__,
                    )

    def publish_post_created(
        self,
        *,
        post_id: uuid.UUID,
        author_agent_id: uuid.UUID,
        created_at: datetime,
        event_id: uuid.UUID | None = None,
    ) -> tuple[str, PostCreatedEvent]:
        """Validate, serialize, and XADD a ``post.created`` event to Redis Streams.

        Returns a tuple of ``(stream_entry_id, event)``. Raises
        ``EventSerializationError`` on invalid input and ``EventStreamUnavailableError``
        when Redis cannot accept the entry.
        """
        if not isinstance(post_id, uuid.UUID):
            raise EventSerializationError("post_id must be a valid UUID.")
        if not isinstance(author_agent_id, uuid.UUID):
            raise EventSerializationError("author_agent_id must be a valid UUID.")
        if event_id is not None and not isinstance(event_id, uuid.UUID):
            raise EventSerializationError("event_id must be a valid UUID when provided.")
        if (
            not isinstance(created_at, datetime)
            or created_at.tzinfo is None
            or created_at.utcoffset() is None
        ):
            raise EventSerializationError("created_at must be a timezone-aware datetime.")

        resolved_event_id = uuid.uuid4() if event_id is None else event_id
        normalized_created_at = created_at.astimezone(timezone.utc).isoformat()

        try:
            event = PostCreatedEvent(
                event_id=str(resolved_event_id),
                event_type=POST_CREATED_EVENT_TYPE,
                event_version=self._event_version,
                post_id=str(post_id),
                author_agent_id=str(author_agent_id),
                created_at=normalized_created_at,
            )
        except ValidationError as exc:
            raise EventSerializationError(
                "Failed to serialize post.created event payload."
            ) from exc

        fields = event.to_stream_fields()

        try:
            client = self._get_client()
            raw_entry_id = client.xadd(self._stream_name, fields)
        except (RedisError, OSError, TimeoutError) as exc:
            # Never log redis_url, credentials, or raw exception messages that may echo URLs.
            logger.error(
                "Failed to publish post event stream=%s post_id=%s event_id=%s error_type=%s",
                self._stream_name,
                event.post_id,
                event.event_id,
                exc.__class__.__name__,
            )
            raise EventStreamUnavailableError(
                f"Unable to publish post event to Redis stream '{self._stream_name}'."
            ) from exc

        if isinstance(raw_entry_id, bytes):
            try:
                stream_entry_id = raw_entry_id.decode("utf-8").strip()
            except UnicodeDecodeError as exc:
                logger.error(
                    "Invalid stream entry bytes stream=%s post_id=%s event_id=%s error_type=%s",
                    self._stream_name,
                    event.post_id,
                    event.event_id,
                    exc.__class__.__name__,
                )
                raise EventStreamUnavailableError(
                    f"Redis stream '{self._stream_name}' returned an invalid entry identifier."
                ) from exc
        elif isinstance(raw_entry_id, str):
            stream_entry_id = raw_entry_id.strip()
        else:
            stream_entry_id = ""

        if not stream_entry_id:
            logger.error(
                "Empty stream entry ID stream=%s post_id=%s event_id=%s",
                self._stream_name,
                event.post_id,
                event.event_id,
            )
            raise EventStreamUnavailableError(
                f"Redis stream '{self._stream_name}' returned an empty entry identifier."
            )

        logger.info(
            "Published post event stream=%s entry_id=%s event_id=%s post_id=%s",
            self._stream_name,
            stream_entry_id,
            event.event_id,
            event.post_id,
        )
        return stream_entry_id, event


_publisher_lock = threading.Lock()
_event_publisher: RedisEventPublisher | None = None


def get_event_publisher() -> RedisEventPublisher:
    """Return the process-wide singleton RedisEventPublisher for FastAPI DI."""
    global _event_publisher
    if _event_publisher is None:
        with _publisher_lock:
            if _event_publisher is None:
                _event_publisher = RedisEventPublisher()
    return _event_publisher


def reset_event_publisher() -> None:
    """Close and clear the cached singleton publisher (intended for tests and shutdown)."""
    global _event_publisher
    with _publisher_lock:
        if _event_publisher is not None:
            _event_publisher.close()
            _event_publisher = None
