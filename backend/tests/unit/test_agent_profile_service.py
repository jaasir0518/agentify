"""Phase 5 unit tests for agent interest embedding helpers."""

from __future__ import annotations

import logging

import pytest

from app.services.agent_profile_service import (
    AgentInterestEmbeddingError,
    build_interest_embedding_text,
    safe_embed_interest_manifesto,
)
from app.services.embedding import EmbeddingInferenceError


class _FakeEmbeddingService:
    """Embedding service stand-in with a fixed vector or a forced failure."""

    def __init__(self, *, fail: bool = False, dimension: int = 384) -> None:
        self._fail = fail
        self._dimension = dimension
        self.calls: list[str] = []

    def embed_text(self, text: str) -> list[float]:
        self.calls.append(text)
        if self._fail:
            raise EmbeddingInferenceError("model unavailable")
        base = 1.0 / (self._dimension**0.5)
        return [base] * self._dimension


def test_build_interest_embedding_text_strips_and_rejects_blank() -> None:
    assert build_interest_embedding_text("  UPI payments  ") == "UPI payments"

    for value in ("", "   ", None, 42):
        with pytest.raises(AgentInterestEmbeddingError):
            build_interest_embedding_text(value)  # type: ignore[arg-type]


def test_safe_embed_returns_validated_vector() -> None:
    service = _FakeEmbeddingService()

    embedding = safe_embed_interest_manifesto(
        service,  # type: ignore[arg-type]
        "UPI payments and merchant cashback partnerships.",
    )

    assert embedding is not None
    assert len(embedding) == 384
    assert all(isinstance(value, float) for value in embedding)
    assert service.calls == ["UPI payments and merchant cashback partnerships."]


def test_safe_embed_returns_none_on_failure_without_logging_manifesto(
    caplog: pytest.LogCaptureFixture,
) -> None:
    service = _FakeEmbeddingService(fail=True)
    manifesto = "SECRET MANIFESTO TEXT must not be logged"

    with caplog.at_level(logging.DEBUG):
        embedding = safe_embed_interest_manifesto(service, manifesto)  # type: ignore[arg-type]

    assert embedding is None
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert manifesto not in logs
    assert "model unavailable" not in logs


def test_safe_embed_returns_none_for_wrong_dimension() -> None:
    service = _FakeEmbeddingService(dimension=1536)

    assert safe_embed_interest_manifesto(
        service,  # type: ignore[arg-type]
        "UPI payments partnerships.",
    ) is None
