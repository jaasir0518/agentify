"""Cross-Encoder reranking with a fail-closed Platt calibration gate.

Why the gate exists:
    ``cross-encoder/ms-marco-MiniLM-L-6-v2`` emits raw logits from a margin-ranking
    objective. Raw logits are **not** probabilities and depend on the model, text
    length, and domain. The 0.75 routing threshold is only meaningful on a calibrated
    probability, so reranking returns ``sigmoid(scale * logit + bias)`` (Platt scaling)
    and never compares a raw logit to the threshold.

Calibration must be approved before it can select recipients:
    Coefficients are used only when an operator sets ``RERANK_PLATT_SCALE``,
    ``RERANK_PLATT_BIAS``, ``RERANK_CALIBRATION_APPROVED=true`` and
    ``RERANK_CALIBRATION_DATASET_REFERENCE``. There is no default calibration.
    The 24 hand-labeled pairs in :mod:`app.services.rerank_calibration_seed` are
    development data: an in-sample fit on them is *not* evidence, so those
    coefficients are not shipped as defaults.

Fail-closed behavior:
    :func:`resolve_calibration` reports why calibration is not usable. When it is not
    ``READY``, :attr:`RelevanceScore.calibrated_score` is ``None`` and the routing
    engine refuses to select recipients. Raw logits stay available for diagnostics
    only and are always labeled as raw.

Security:
    Post text and agent manifestos are untrusted data. They are passed only as
    model input text and are never logged or framed as instructions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
import logging
import math
import threading
from typing import Any

from app.core.config import get_settings

logger = logging.getLogger(__name__)

# Cross-Encoder pair classification is bounded; reject nonsensical batch sizes.
_MAX_BATCH_SIZE: int = 256

# Guard the sigmoid exponent so extreme logits cannot raise OverflowError.
_MAX_EXPONENT: float = 700.0


class RerankerError(Exception):
    """Base domain exception for Cross-Encoder reranking failures."""


class RerankerModelLoadError(RerankerError):
    """Raised when the Cross-Encoder model cannot be initialized."""


class RerankerInferenceError(RerankerError):
    """Raised when Cross-Encoder inference fails at runtime."""


class RerankerValidationError(RerankerError):
    """Raised when reranker inputs, configuration, or outputs fail validation."""


def _require_finite_number(value: Any, *, field_name: str) -> float:
    """Convert a value to float and reject bools, non-numbers, and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RerankerValidationError(f"{field_name} must be a real number.")
    result = float(value)
    if not math.isfinite(result):
        raise RerankerValidationError(f"{field_name} must be finite.")
    return result


class CalibrationStatus(str, Enum):
    """Reason why calibrated relevance scores are, or are not, usable."""

    READY = "ready"
    NOT_CONFIGURED = "not_configured"
    NOT_APPROVED = "not_approved"
    MISSING_PROVENANCE = "missing_provenance"
    INVALID_COEFFICIENTS = "invalid_coefficients"


@dataclass(frozen=True)
class CalibrationState:
    """Result of the calibration-readiness check.

    ``calibrator`` is populated only when ``status`` is ``READY``. Every other status
    must fail closed: routing may report raw diagnostic scores but must not select
    recipients.
    """

    status: CalibrationStatus
    calibrator: PlattCalibrator | None
    detail: str
    dataset_reference: str = ""

    @property
    def ready(self) -> bool:
        """Return True only when an approved calibrator is loaded."""
        return self.status is CalibrationStatus.READY and self.calibrator is not None


def resolve_calibration(settings: Any = None) -> CalibrationState:
    """Check whether configured calibration may be used for recipient selection.

    A calibration is usable only when coefficients exist, an operator explicitly
    approved them, and the labeled dataset that produced them is named. Never returns
    a calibrator on a failed check.
    """
    resolved = get_settings() if settings is None else settings

    scale = getattr(resolved, "rerank_platt_scale", None)
    bias = getattr(resolved, "rerank_platt_bias", None)
    approved = bool(getattr(resolved, "rerank_calibration_approved", False))
    reference = getattr(resolved, "rerank_calibration_dataset_reference", "") or ""

    if scale is None or bias is None:
        return CalibrationState(
            status=CalibrationStatus.NOT_CONFIGURED,
            calibrator=None,
            detail=(
                "RERANK_PLATT_SCALE and RERANK_PLATT_BIAS are not both set; "
                "no calibration is available"
            ),
        )

    if not approved:
        return CalibrationState(
            status=CalibrationStatus.NOT_APPROVED,
            calibrator=None,
            detail="RERANK_CALIBRATION_APPROVED is not true; coefficients are not approved",
        )

    if not isinstance(reference, str) or not reference.strip():
        return CalibrationState(
            status=CalibrationStatus.MISSING_PROVENANCE,
            calibrator=None,
            detail=(
                "RERANK_CALIBRATION_DATASET_REFERENCE is required to identify the "
                "labeled dataset behind the coefficients"
            ),
        )

    try:
        calibrator = PlattCalibrator(scale, bias)
    except RerankerValidationError as exc:
        return CalibrationState(
            status=CalibrationStatus.INVALID_COEFFICIENTS,
            calibrator=None,
            detail=str(exc),
            dataset_reference=reference.strip(),
        )

    return CalibrationState(
        status=CalibrationStatus.READY,
        calibrator=calibrator,
        detail="approved calibration loaded",
        dataset_reference=reference.strip(),
    )


@dataclass(frozen=True)
class RelevanceScore:
    """A Cross-Encoder pair score: raw model output plus optional calibrated value.

    ``raw_score`` is the uncalibrated Cross-Encoder logit and is for diagnostics only.
    ``calibrated_score`` is ``None`` when no approved calibration exists; ``None`` must
    never be compared with the 0.75 threshold or turned into a recipient selection.
    """

    raw_score: float
    calibrated_score: float | None = None


class PlattCalibrator:
    """Logistic (Platt) calibration of raw Cross-Encoder logits.

    ``calibrated = sigmoid(scale * raw + bias)``. The mapping is strictly monotonic
    and bounded in ``[0, 1]``, so ordering is unchanged while the score becomes a
    probability that the configured threshold can be compared against.
    """

    def __init__(self, scale: float, bias: float) -> None:
        resolved_scale = _require_finite_number(scale, field_name="scale")
        if resolved_scale <= 0.0:
            raise RerankerValidationError("Platt calibration scale must be positive.")

        self._scale = resolved_scale
        self._bias = _require_finite_number(bias, field_name="bias")

    @property
    def scale(self) -> float:
        """Return the fitted Platt scale coefficient."""
        return self._scale

    @property
    def bias(self) -> float:
        """Return the fitted Platt bias (intercept) term."""
        return self._bias

    def calibrate(self, raw_score: float) -> float:
        """Map a raw Cross-Encoder logit to a calibrated probability in ``[0, 1]``."""
        resolved_raw = _require_finite_number(raw_score, field_name="raw_score")
        exponent = self._scale * resolved_raw + self._bias
        if exponent > _MAX_EXPONENT:
            return 1.0
        if exponent < -_MAX_EXPONENT:
            return 0.0
        return 1.0 / (1.0 + math.exp(-exponent))


def fit_platt_scaling(
    raw_scores: Sequence[float],
    labels: Sequence[int],
    *,
    max_iter: int = 1000,
) -> tuple[float, float]:
    """Fit Platt scaling parameters on labeled pairs and return ``(scale, bias)``.

    Uses L2-regularized logistic regression on the single logit feature. Requires
    both classes to be present; refuses degenerate input instead of returning a
    meaningless mapping.
    """
    scores = list(raw_scores)
    resolved_labels = list(labels)

    if len(scores) != len(resolved_labels):
        raise RerankerValidationError(
            "raw_scores and labels must have the same length."
        )
    if len(scores) < 2:
        raise RerankerValidationError("At least two labeled pairs are required.")
    if any(label not in (0, 1) for label in resolved_labels):
        raise RerankerValidationError("labels must contain only 0 or 1.")
    if len(set(resolved_labels)) != 2:
        raise RerankerValidationError("labels must contain both classes (0 and 1).")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise RerankerValidationError("max_iter must be a positive integer.")

    finite_scores = [
        _require_finite_number(score, field_name="raw_score") for score in scores
    ]

    from sklearn.linear_model import LogisticRegression

    try:
        # scikit-learn >= 1.10 renamed the inverse-regularization "C" to "alpha".
        model = LogisticRegression(solver="lbfgs", alpha=1.0, max_iter=max_iter)
        model.fit([[score] for score in finite_scores], resolved_labels)
    except TypeError:
        model = LogisticRegression(solver="lbfgs", C=1.0, max_iter=max_iter)
        model.fit([[score] for score in finite_scores], resolved_labels)

    scale = float(model.coef_[0][0])
    bias = float(model.intercept_[0])
    if not math.isfinite(scale) or scale <= 0.0:
        raise RerankerValidationError("Fitted Platt scale must be finite and positive.")
    if not math.isfinite(bias):
        raise RerankerValidationError("Fitted Platt bias must be finite.")
    return scale, bias


def _default_model_loader(model_name: str) -> Any:
    """Import and instantiate the Cross-Encoder lazily to keep imports fast."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def _identity_activation() -> Any:
    """Return a no-op activation so the model exposes raw logits."""
    from torch import nn

    return nn.Identity()


def _extract_scores(raw_scores: Any, *, expected: int) -> list[float]:
    """Flatten numpy/torch/list model output into ``expected`` finite floats."""
    if raw_scores is None:
        raise RerankerValidationError("Cross-Encoder returned no scores.")

    converted = raw_scores
    if hasattr(converted, "detach") and callable(converted.detach):
        converted = converted.detach()
    if hasattr(converted, "cpu") and callable(converted.cpu):
        converted = converted.cpu()
    if hasattr(converted, "tolist") and callable(converted.tolist):
        converted = converted.tolist()

    if isinstance(converted, (str, bytes, bytearray, dict, set)):
        raise RerankerValidationError("Cross-Encoder scores must be numeric.")
    if isinstance(converted, (int, float)) and not isinstance(converted, bool):
        items: list[Any] = [converted]
    elif isinstance(converted, Sequence):
        items = list(converted)
    else:
        raise RerankerValidationError("Cross-Encoder scores must be a numeric sequence.")

    scores: list[float] = []
    for item in items:
        if isinstance(item, (list, tuple)) and len(item) == 1:
            item = item[0]
        if hasattr(item, "item") and callable(item.item):
            item = item.item()
        scores.append(_require_finite_number(item, field_name="cross_encoder_score"))

    if len(scores) != expected:
        raise RerankerValidationError(
            f"Expected {expected} Cross-Encoder scores, got {len(scores)}."
        )
    return scores


class CrossEncoderReranker:
    """Thread-safe Cross-Encoder that scores (post text, agent manifesto) pairs.

    The model loads once per process on first use. Raw logits are calibrated with
    :class:`PlattCalibrator` before any threshold comparison.
    """

    def __init__(
        self,
        *,
        model_name: str | None = None,
        calibrator: PlattCalibrator | None = None,
        model: Any | None = None,
        model_loader: Callable[[str], Any] | None = None,
        batch_size: int = 16,
    ) -> None:
        settings = get_settings()

        resolved_model_name = (
            settings.reranker_model_name if model_name is None else model_name
        )
        if not isinstance(resolved_model_name, str) or not resolved_model_name.strip():
            raise RerankerValidationError(
                "Reranker model_name must be a non-empty string."
            )

        if calibrator is not None and not isinstance(calibrator, PlattCalibrator):
            raise RerankerValidationError(
                "calibrator must be a PlattCalibrator instance."
            )

        if calibrator is None:
            # Production path: build calibration from the gated settings object.
            self.calibration_state = resolve_calibration(settings)
        else:
            # An explicit calibrator is an explicit caller-owned decision (tests and
            # offline tooling). Production code must never pass one.
            self.calibration_state = CalibrationState(
                status=CalibrationStatus.READY,
                calibrator=calibrator,
                detail="explicit calibrator supplied by the caller",
            )

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise RerankerValidationError("batch_size must be an integer.")
        if not 1 <= batch_size <= _MAX_BATCH_SIZE:
            raise RerankerValidationError(
                f"batch_size must be between 1 and {_MAX_BATCH_SIZE}."
            )

        if model is not None and not callable(getattr(model, "predict", None)):
            raise RerankerModelLoadError(
                "Provided reranker model does not expose a callable predict() method."
            )
        if model_loader is not None and not callable(model_loader):
            raise RerankerValidationError("model_loader must be callable.")

        self.model_name: str = resolved_model_name.strip()
        self.batch_size: int = batch_size
        self.calibrator: PlattCalibrator | None = self.calibration_state.calibrator
        self._model: Any | None = model
        self._model_loader: Callable[[str], Any] = model_loader or _default_model_loader
        self._lock = threading.Lock()

    def _model_for_inference(self) -> Any:
        """Load and cache the Cross-Encoder once per process in a thread-safe way."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            try:
                loaded_model = self._model_loader(self.model_name)
            except RerankerModelLoadError:
                raise
            except Exception as exc:
                logger.error(
                    "Failed to load reranker model=%s: %s",
                    self.model_name,
                    exc.__class__.__name__,
                )
                raise RerankerModelLoadError(
                    f"Failed to load reranker model '{self.model_name}'."
                ) from exc

            if loaded_model is None or not callable(
                getattr(loaded_model, "predict", None)
            ):
                raise RerankerModelLoadError(
                    f"Loaded reranker model '{self.model_name}' does not provide predict()."
                )

            self._model = loaded_model
            logger.info("Loaded reranker model=%s", self.model_name)
            return self._model

    def warmup(self) -> None:
        """Eagerly load the Cross-Encoder into memory for this process."""
        self._model_for_inference()

    def _predict_raw(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Run Cross-Encoder inference and return raw, uncalibrated logits."""
        model = self._model_for_inference()

        try:
            try:
                raw = model.predict(
                    pairs,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                    activation_fn=_identity_activation(),
                )
            except (TypeError, ImportError):
                # Older sentence-transformers versions reject activation_fn; their
                # default output is already the raw logit on this model family.
                raw = model.predict(
                    pairs,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                )
        except RerankerError:
            raise
        except Exception as exc:
            # Never log manifestos or post text; record only model and error class.
            logger.error(
                "Reranker inference failed for model=%s: %s",
                self.model_name,
                exc.__class__.__name__,
            )
            raise RerankerInferenceError(
                f"Reranker inference failed for model '{self.model_name}'."
            ) from exc

        return _extract_scores(raw, expected=len(pairs))

    def score_pairs(
        self,
        post_text: str,
        candidate_texts: Sequence[str],
    ) -> list[RelevanceScore]:
        """Score one post text against ordered candidate texts.

        Returns scores in the same order as ``candidate_texts``. Each entry carries
        the raw logit and, only when an approved calibration is loaded, its calibrated
        probability.
        """
        if not isinstance(post_text, str) or not post_text.strip():
            raise RerankerValidationError("post_text must be a non-empty string.")
        if isinstance(candidate_texts, (str, bytes, bytearray)):
            raise RerankerValidationError("candidate_texts must be a sequence of strings.")

        texts = list(candidate_texts)
        if not texts:
            raise RerankerValidationError("candidate_texts must not be empty.")
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise RerankerValidationError(
                    "Every candidate text must be a non-empty string."
                )

        pairs = [(post_text.strip(), text.strip()) for text in texts]
        raw_scores = self._predict_raw(pairs)
        calibrator = self.calibrator

        return [
            RelevanceScore(
                raw_score=raw_score,
                calibrated_score=(
                    None if calibrator is None else calibrator.calibrate(raw_score)
                ),
            )
            for raw_score in raw_scores
        ]


_reranker_lock = threading.Lock()
_reranker_singleton: CrossEncoderReranker | None = None


def get_reranker() -> CrossEncoderReranker:
    """Return the process-wide Cross-Encoder reranker singleton."""
    global _reranker_singleton

    if _reranker_singleton is not None:
        return _reranker_singleton

    with _reranker_lock:
        if _reranker_singleton is None:
            _reranker_singleton = CrossEncoderReranker()
        return _reranker_singleton


def reset_reranker() -> None:
    """Reset the reranker singleton (intended for tests and process shutdown)."""
    global _reranker_singleton

    with _reranker_lock:
        _reranker_singleton = None
