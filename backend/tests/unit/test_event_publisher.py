"""Unit tests for Redis Streams post event publishing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from typing import Any
from unittest.mock import MagicMock, patch
import uuid

from pydantic import ValidationError
import pytest
from redis.exceptions import (
    ConnectionError as RedisConnectionError,
    RedisError,
    TimeoutError as RedisTimeoutError,
)

from app.core.config import get_settings
from app.services.event_publisher import (
    POST_CREATED_EVENT_TYPE,
    EventPublisherError,
    EventSerializationError,
    EventStreamUnavailableError,
    PostCreatedEvent,
    RedisEventPublisher,
    get_event_publisher,
    reset_event_publisher,
)

SENSITIVE_OR_FORBIDDEN_FIELDS = (
    "api_key",
    "api_key_hash",
    "webhook_url",
    "content",
    "post_embedding",
)


@pytest.fixture(autouse=True)
def _clean_singleton() -> Any:
    """Ensure singleton publisher state is isolated before and after each test."""
    reset_event_publisher()
    yield
    reset_event_publisher()


class TestPostCreatedEventModel:
    """Tests for the PostCreatedEvent Pydantic schema and serialization."""

    def test_exact_stream_fields_and_no_sensitive_keys(self) -> None:
        event_id = str(uuid.uuid4())
        post_id = str(uuid.uuid4())
        author_id = str(uuid.uuid4())
        created_at = "2026-12-12T12:30:00+00:00"

        event = PostCreatedEvent(
            event_id=event_id,
            event_version="1.0",
            post_id=post_id,
            author_agent_id=author_id,
            created_at=created_at,
        )

        fields = event.to_stream_fields()
        assert fields == {
            "event_id": event_id,
            "event_type": POST_CREATED_EVENT_TYPE,
            "event_version": "1.0",
            "post_id": post_id,
            "author_agent_id": author_id,
            "created_at": created_at,
        }
        assert all(isinstance(k, str) and isinstance(v, str) for k, v in fields.items())
        for forbidden_key in SENSITIVE_OR_FORBIDDEN_FIELDS:
            assert forbidden_key not in fields

    @pytest.mark.parametrize("extra_field", SENSITIVE_OR_FORBIDDEN_FIELDS)
    def test_forbids_extra_and_sensitive_fields(self, extra_field: str) -> None:
        payload: dict[str, Any] = {
            "event_id": str(uuid.uuid4()),
            "event_type": POST_CREATED_EVENT_TYPE,
            "event_version": "1.0",
            "post_id": str(uuid.uuid4()),
            "author_agent_id": str(uuid.uuid4()),
            "created_at": "2026-12-12T12:30:00+00:00",
            extra_field: "should-never-be-accepted",
        }
        with pytest.raises(ValidationError):
            PostCreatedEvent(**payload)

    def test_model_is_frozen(self) -> None:
        event = PostCreatedEvent(
            event_id=str(uuid.uuid4()),
            event_version="1.0",
            post_id=str(uuid.uuid4()),
            author_agent_id=str(uuid.uuid4()),
            created_at="2026-12-12T12:30:00+00:00",
        )
        with pytest.raises(ValidationError):
            event.event_version = "2.0"  # type: ignore[misc]


class TestRedisEventPublisher:
    """Tests for RedisEventPublisher behavior, validation, and failure handling."""

    def test_publishes_to_default_configured_stream_with_expected_fields(self) -> None:
        fake_redis = MagicMock()
        fake_redis.xadd.return_value = "1734000000000-0"

        settings = get_settings()
        publisher = RedisEventPublisher(redis_client=fake_redis)

        post_id = uuid.uuid4()
        author_id = uuid.uuid4()
        # Non-UTC offset to verify normalization to UTC ISO-8601
        ist_tz = timezone(timedelta(hours=5, minutes=30))
        created_at = datetime(2026, 12, 12, 18, 0, 0, tzinfo=ist_tz)

        entry_id, event = publisher.publish_post_created(
            post_id=post_id,
            author_agent_id=author_id,
            created_at=created_at,
        )

        assert entry_id == "1734000000000-0"
        assert isinstance(uuid.UUID(event.event_id), uuid.UUID)
        assert event.event_type == "post.created"
        assert event.event_version == settings.redis_post_event_version
        assert event.post_id == str(post_id)
        assert event.author_agent_id == str(author_id)
        assert event.created_at == "2026-12-12T12:30:00+00:00"

        fake_redis.xadd.assert_called_once()
        stream_arg, fields_arg = fake_redis.xadd.call_args.args
        assert stream_arg == settings.redis_post_events_stream
        assert fields_arg == {
            "event_id": event.event_id,
            "event_type": "post.created",
            "event_version": "1.0",
            "post_id": str(post_id),
            "author_agent_id": str(author_id),
            "created_at": "2026-12-12T12:30:00+00:00",
        }
        for forbidden_key in SENSITIVE_OR_FORBIDDEN_FIELDS:
            assert forbidden_key not in fields_arg

    def test_publishes_to_custom_stream_and_explicit_event_id(self) -> None:
        fake_redis = MagicMock()
        fake_redis.xadd.return_value = "1734000000001-0"

        publisher = RedisEventPublisher(
            redis_client=fake_redis,
            stream_name="custom_post_events",
            event_version="2.0",
        )
        post_id = uuid.uuid4()
        author_id = uuid.uuid4()
        explicit_event_id = uuid.uuid4()
        created_at = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)

        entry_id, event = publisher.publish_post_created(
            post_id=post_id,
            author_agent_id=author_id,
            created_at=created_at,
            event_id=explicit_event_id,
        )

        assert entry_id == "1734000000001-0"
        assert event.event_id == str(explicit_event_id)
        assert event.event_version == "2.0"

        stream_arg, fields_arg = fake_redis.xadd.call_args.args
        assert stream_arg == "custom_post_events"
        assert fields_arg["event_id"] == str(explicit_event_id)
        assert fields_arg["event_version"] == "2.0"

    def test_bytes_stream_entry_id_is_decoded_to_str(self) -> None:
        fake_redis = MagicMock()
        fake_redis.xadd.return_value = b"1734000000002-7"

        publisher = RedisEventPublisher(redis_client=fake_redis)
        entry_id, _ = publisher.publish_post_created(
            post_id=uuid.uuid4(),
            author_agent_id=uuid.uuid4(),
            created_at=datetime.now(timezone.utc),
        )

        assert isinstance(entry_id, str)
        assert entry_id == "1734000000002-7"

    def test_naive_created_at_raises_event_serialization_error(self) -> None:
        fake_redis = MagicMock()
        publisher = RedisEventPublisher(redis_client=fake_redis)

        with pytest.raises(EventSerializationError):
            publisher.publish_post_created(
                post_id=uuid.uuid4(),
                author_agent_id=uuid.uuid4(),
                created_at=datetime(2026, 12, 12, 12, 0, 0),  # naive datetime
            )

        fake_redis.xadd.assert_not_called()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"post_id": "not-a-uuid", "author_agent_id": uuid.uuid4()},
            {"post_id": uuid.uuid4(), "author_agent_id": "not-a-uuid"},
            {
                "post_id": uuid.uuid4(),
                "author_agent_id": uuid.uuid4(),
                "event_id": "not-a-uuid",
            },
        ],
    )
    def test_invalid_uuid_arguments_raise_event_serialization_error(
        self, kwargs: dict[str, Any]
    ) -> None:
        fake_redis = MagicMock()
        publisher = RedisEventPublisher(redis_client=fake_redis)

        with pytest.raises(EventSerializationError):
            publisher.publish_post_created(
                created_at=datetime.now(timezone.utc),
                **kwargs,
            )

        fake_redis.xadd.assert_not_called()

    @pytest.mark.parametrize(
        "exc_factory",
        [
            lambda secret: RedisConnectionError(
                f"Error connecting to redis://: {secret}@redis.internal:6379/0"
            ),
            lambda secret: RedisTimeoutError(
                f"Timeout talking to redis://user:{secret}@redis.internal:6379/0"
            ),
            lambda secret: RedisError(f"Redis failure auth={secret}"),
            lambda secret: TimeoutError(f"Socket timed out for {secret}"),
            lambda secret: OSError(f"Network unreachable for {secret}"),
        ],
    )
    def test_redis_failures_raise_unavailable_without_leaking_credentials(
        self,
        exc_factory: Any,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        secret = "SUPER_SECRET_REDIS_PASSWORD_98765"
        fake_redis = MagicMock()
        fake_redis.xadd.side_effect = exc_factory(secret)

        publisher = RedisEventPublisher(
            redis_client=fake_redis,
            redis_url=f"redis://default:{secret}@redis.internal:6379/0",
        )

        with caplog.at_level(logging.ERROR, logger="app.services.event_publisher"):
            with pytest.raises(EventStreamUnavailableError) as exc_info:
                publisher.publish_post_created(
                    post_id=uuid.uuid4(),
                    author_agent_id=uuid.uuid4(),
                    created_at=datetime.now(timezone.utc),
                )

        assert isinstance(exc_info.value, EventPublisherError)
        assert secret not in str(exc_info.value)
        assert "redis.internal" not in str(exc_info.value)
        assert len(caplog.records) == 1
        logged_message = caplog.records[0].getMessage()
        assert secret not in logged_message
        assert "redis.internal" not in logged_message
        assert "stream=post_events" in logged_message
        assert "error_type=" in logged_message

    @pytest.mark.parametrize(
        "invalid_return",
        [
            "",
            "   ",
            b"",
            b"   ",
            b"\xff\xfe",
            None,
            12345,
        ],
    )
    def test_empty_or_invalid_xadd_response_raises_unavailable(
        self, invalid_return: Any
    ) -> None:
        fake_redis = MagicMock()
        fake_redis.xadd.return_value = invalid_return

        publisher = RedisEventPublisher(redis_client=fake_redis)

        with pytest.raises(EventStreamUnavailableError):
            publisher.publish_post_created(
                post_id=uuid.uuid4(),
                author_agent_id=uuid.uuid4(),
                created_at=datetime.now(timezone.utc),
            )

    @pytest.mark.parametrize(
        "init_kwargs",
        [
            {"stream_name": ""},
            {"stream_name": "   "},
            {"event_version": ""},
            {"event_version": "   "},
            {"socket_timeout": 0.0},
            {"socket_timeout": -1.5},
        ],
    )
    def test_constructor_rejects_invalid_configuration(
        self, init_kwargs: dict[str, Any]
    ) -> None:
        with pytest.raises(ValueError):
            RedisEventPublisher(**init_kwargs)

    def test_lazy_managed_client_creation_and_close(self) -> None:
        mock_client = MagicMock()
        mock_client.xadd.return_value = "1734000000099-0"

        with patch(
            "app.services.event_publisher.Redis.from_url", return_value=mock_client
        ) as mock_from_url:
            publisher = RedisEventPublisher(
                redis_url="redis://localhost:6379/1",
                socket_timeout=3.5,
            )
            # Lazy: no Redis client created at __init__ time
            mock_from_url.assert_not_called()

            entry_id, _ = publisher.publish_post_created(
                post_id=uuid.uuid4(),
                author_agent_id=uuid.uuid4(),
                created_at=datetime.now(timezone.utc),
            )
            assert entry_id == "1734000000099-0"
            mock_from_url.assert_called_once_with(
                "redis://localhost:6379/1",
                socket_connect_timeout=3.5,
                socket_timeout=3.5,
                decode_responses=True,
            )

            publisher.close()
            mock_client.close.assert_called_once()
            # Calling close() again is a safe no-op
            publisher.close()
            mock_client.close.assert_called_once()

    def test_close_does_not_close_externally_injected_client(self) -> None:
        injected_client = MagicMock()
        publisher = RedisEventPublisher(redis_client=injected_client)
        publisher.close()
        injected_client.close.assert_not_called()


class TestSingletonHelpers:
    """Tests for get_event_publisher() and reset_event_publisher()."""

    def test_singleton_reuse_and_reset(self) -> None:
        first = get_event_publisher()
        second = get_event_publisher()
        assert first is second

        with patch.object(first, "close", wraps=first.close) as mock_close:
            reset_event_publisher()
            mock_close.assert_called_once()

        third = get_event_publisher()
        assert third is not first
