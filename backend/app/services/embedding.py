"""Embedding generation service backed by sentence-transformers/all-MiniLM-L6-v2.

Responsibilities:
- Construct deterministic text input from untrusted post fields (strictly as data).
- Lazily load and reuse the SentenceTransformer model once per process (thread-safe).
- Strictly validate output shape, fixed 384-dimensionality, finiteness, non-zero norm,
  and unit L2 normalization for consistent pgvector cosine similarity queries.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import inspect
import logging
import math
import threading
from typing import Any

from app.core.config import get_settings
from app.database.base import EMBEDDING_DIMENSION

logger = logging.getLogger(__name__)

# Fixed 384-dimensional contract matching PostgreSQL vector(384) and all-MiniLM-L6-v2.
EXPECTED_EMBEDDING_DIMENSION: int = EMBEDDING_DIMENSION

# Reject zero and numerically degenerate vectors rather than silently storing meaningless embeddings.
_MIN_VECTOR_NORM: float = 1e-12


class EmbeddingServiceError(Exception):
    """Base domain exception for embedding generation failures."""


class EmbeddingModelLoadError(EmbeddingServiceError):
    """Raised when the embedding model cannot be initialized or loaded."""


class EmbeddingInferenceError(EmbeddingServiceError):
    """Raised when model inference fails at runtime."""


class EmbeddingValidationError(EmbeddingServiceError):
    """Raised when embedding inputs, configuration, or model outputs fail validation."""


def _default_model_loader(model_name: str) -> Any:
    """Import and instantiate SentenceTransformer lazily to keep module imports fast."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def build_post_embedding_text(title: str, content: str) -> str:
    """Build deterministic embedding input text from a post's title and content.

    Post text is treated strictly as untrusted data (no prompt framing or instructions).
    """
    if not isinstance(title, str) or not isinstance(content, str):
        raise EmbeddingValidationError("Post title and content must be strings.")

    cleaned_title = title.strip()
    cleaned_content = content.strip()
    if not cleaned_title:
        raise EmbeddingValidationError("Post title must not be empty or whitespace-only.")
    if not cleaned_content:
        raise EmbeddingValidationError("Post content must not be empty or whitespace-only.")

    return f"{cleaned_title}\n\n{cleaned_content}"


def _invoke_encode(model: Any, text: str) -> Any:
    """Invoke model.encode with normalize_embeddings=True when supported by the encoder."""
    encode_fn = model.encode
    try:
        signature = inspect.signature(encode_fn)
    except (TypeError, ValueError):
        return encode_fn(text, normalize_embeddings=True)

    params = signature.parameters
    accepts_normalize = "normalize_embeddings" in params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    if accepts_normalize:
        return encode_fn(text, normalize_embeddings=True)
    return encode_fn(text)


def _extract_raw_sequence(raw_embedding: Any) -> list[Any]:
    """Extract a 1D Python list from an array, tensor, or sequence; reject invalid shapes."""
    if raw_embedding is None:
        raise EmbeddingValidationError("Embedding output must not be None.")

    if isinstance(raw_embedding, (str, bytes, bytearray, dict, set)):
        raise EmbeddingValidationError("Embedding output must be a 1D numeric vector.")

    if hasattr(raw_embedding, "ndim"):
        ndim = getattr(raw_embedding, "ndim")
        if isinstance(ndim, bool) or not isinstance(ndim, int) or ndim != 1:
            raise EmbeddingValidationError(
                f"Embedding output must be a 1D vector, got ndim={ndim!r}."
            )

        converted = raw_embedding
        if hasattr(converted, "detach") and callable(converted.detach):
            converted = converted.detach()
        if hasattr(converted, "cpu") and callable(converted.cpu):
            converted = converted.cpu()
        if hasattr(converted, "tolist") and callable(converted.tolist):
            items = converted.tolist()
        else:
            items = list(converted)
    elif isinstance(raw_embedding, Sequence):
        items = list(raw_embedding)
    else:
        raise EmbeddingValidationError(
            f"Unsupported embedding output type: {type(raw_embedding).__name__}."
        )

    if not isinstance(items, list):
        raise EmbeddingValidationError("Embedding output must convert to a 1D list.")

    for item in items:
        if isinstance(item, (list, tuple, dict, set, str, bytes, bytearray)) or (
            hasattr(item, "ndim") and getattr(item, "ndim") != 0
        ):
            raise EmbeddingValidationError("Embedding output must be a flat 1D vector.")

    return items


def _validate_and_normalize_embedding(
    raw_embedding: Any,
    expected_dimension: int,
) -> list[float]:
    """Validate embedding structure, dimension, finiteness, and normalize to unit L2 norm."""
    items = _extract_raw_sequence(raw_embedding)

    if len(items) != expected_dimension:
        raise EmbeddingValidationError(
            f"Embedding dimension mismatch: expected {expected_dimension}, got {len(items)}."
        )

    values: list[float] = []
    for item in items:
        # Unwrap NumPy / PyTorch 0-D scalars so bool_ / float32 convert to native Python types.
        if hasattr(item, "item") and callable(item.item):
            item = item.item()

        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise EmbeddingValidationError(
                "Embedding vector elements must be real numbers (booleans are rejected)."
            )

        value = float(item)
        if not math.isfinite(value):
            raise EmbeddingValidationError(
                "Embedding vector contains non-finite values (NaN or Inf)."
            )
        values.append(value)

    norm = math.hypot(*values)
    if not math.isfinite(norm) or norm <= _MIN_VECTOR_NORM:
        raise EmbeddingValidationError(
            "Embedding vector L2 norm must be finite and strictly positive."
        )

    # Always re-normalize so cosine distance (vector_cosine_ops) is consistent across encoders.
    normalized = [value / norm for value in values]
    if not all(math.isfinite(value) for value in normalized):
        raise EmbeddingValidationError(
            "Normalized embedding vector contains non-finite values."
        )

    return normalized


class EmbeddingService:
    """Thread-safe service that generates validated 384-dim unit-normalized embeddings."""

    def __init__(
        self,
        *,
        model_name: str | None = None,
        expected_dimension: int | None = None,
        model: Any | None = None,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        settings = get_settings()

        resolved_model_name = (
            settings.embedding_model_name if model_name is None else model_name
        )
        if not isinstance(resolved_model_name, str) or not resolved_model_name.strip():
            raise EmbeddingValidationError(
                "Embedding model_name must be a non-empty string."
            )

        resolved_dimension = (
            settings.embedding_dimension
            if expected_dimension is None
            else expected_dimension
        )
        if (
            isinstance(resolved_dimension, bool)
            or not isinstance(resolved_dimension, int)
            or resolved_dimension != EXPECTED_EMBEDDING_DIMENSION
        ):
            raise EmbeddingValidationError(
                f"Expected embedding dimension must be {EXPECTED_EMBEDDING_DIMENSION}, "
                f"got {resolved_dimension!r}."
            )

        if model is not None and not callable(getattr(model, "encode", None)):
            raise EmbeddingModelLoadError(
                "Provided embedding model does not expose a callable encode() method."
            )

        if model_loader is not None and not callable(model_loader):
            raise EmbeddingValidationError("model_loader must be callable.")

        self.model_name: str = resolved_model_name.strip()
        self.expected_dimension: int = resolved_dimension
        self._model: Any | None = model
        self._model_loader: Callable[[str], Any] = model_loader or _default_model_loader
        self._lock = threading.Lock()

    def _get_or_load_model(self) -> Any:
        """Load the embedding model once on first use in a thread-safe manner."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            try:
                loaded_model = self._model_loader(self.model_name)
            except EmbeddingModelLoadError:
                raise
            except Exception as exc:
                logger.error(
                    "Failed to load embedding model=%s: %s",
                    self.model_name,
                    exc.__class__.__name__,
                )
                raise EmbeddingModelLoadError(
                    f"Failed to load embedding model '{self.model_name}'."
                ) from exc

            if loaded_model is None or not callable(
                getattr(loaded_model, "encode", None)
            ):
                logger.error(
                    "Loaded embedding model=%s lacks a callable encode() method.",
                    self.model_name,
                )
                raise EmbeddingModelLoadError(
                    f"Loaded embedding model '{self.model_name}' does not provide encode()."
                )

            self._model = loaded_model
            logger.info("Loaded embedding model=%s", self.model_name)
            return self._model

    def warmup(self) -> None:
        """Eagerly load the embedding model into memory for this process."""
        self._get_or_load_model()

    def build_post_text(self, title: str, content: str) -> str:
        """Construct normalized embedding text from a post's title and content."""
        return build_post_embedding_text(title, content)

    def embed_text(self, text: str) -> list[float]:
        """Encode untrusted text into a validated, unit-normalized 384-dim float vector."""
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingValidationError(
                "Input text for embedding must be a non-empty string."
            )

        cleaned_text = text.strip()
        model = self._get_or_load_model()

        try:
            raw_embedding = _invoke_encode(model, cleaned_text)
        except EmbeddingServiceError:
            raise
        except Exception as exc:
            # Never log untrusted text content; record only model name and exception class.
            logger.error(
                "Embedding inference failed for model=%s: %s",
                self.model_name,
                exc.__class__.__name__,
            )
            raise EmbeddingInferenceError(
                f"Embedding inference failed for model '{self.model_name}'."
            ) from exc

        return _validate_and_normalize_embedding(raw_embedding, self.expected_dimension)

    def embed_post(self, title: str, content: str) -> list[float]:
        """Generate a validated 384-dim unit-normalized embedding for a post."""
        return self.embed_text(self.build_post_text(title, content))


_singleton_lock = threading.Lock()
_embedding_service_singleton: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    """Return the process-wide thread-safe EmbeddingService singleton."""
    global _embedding_service_singleton

    if _embedding_service_singleton is not None:
        return _embedding_service_singleton

    with _singleton_lock:
        if _embedding_service_singleton is None:
            _embedding_service_singleton = EmbeddingService()
        return _embedding_service_singleton


def reset_embedding_service() -> None:
    """Reset the process-wide EmbeddingService singleton (intended for test isolation)."""
    global _embedding_service_singleton

    with _singleton_lock:
        _embedding_service_singleton = None
