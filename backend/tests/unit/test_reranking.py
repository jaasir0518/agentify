"""Phase 5 unit tests for Platt calibration and Cross-Encoder reranking."""

from __future__ import annotations

import logging
import math

import pytest

from app.services.reranking import (
    CrossEncoderReranker,
    PlattCalibrator,
    RerankerInferenceError,
    RerankerModelLoadError,
    RerankerValidationError,
    RelevanceScore,
    fit_platt_scaling,
    get_reranker,
    reset_reranker,
)


class _FakeCrossEncoder:
    """Minimal Cross-Encoder stand-in that returns preset raw logits."""

    def __init__(self, scores: list[float] | None = None) -> None:
        self._scores = scores if scores is not None else []
        self.calls: list[list[tuple[str, str]]] = []
        self.kwargs: list[dict[str, object]] = []

    def predict(self, pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
        self.calls.append(list(pairs))
        self.kwargs.append(dict(kwargs))
        return list(self._scores)


class _BrokenCrossEncoder:
    """Cross-Encoder stand-in whose inference always fails."""

    def predict(self, pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
        raise ValueError("boom with secret manifesto text")


# ---------------------------------------------------------------------------
# Platt calibration
# ---------------------------------------------------------------------------


def test_platt_calibration_maps_logits_to_bounded_monotonic_probabilities() -> None:
    calibrator = PlattCalibrator(scale=1.0, bias=0.0)

    low = calibrator.calibrate(-8.0)
    high = calibrator.calibrate(2.0)

    assert 0.0 <= low < high <= 1.0
    assert low == pytest.approx(1.0 / (1.0 + math.exp(8.0)))
    assert calibrator.calibrate(0.0) == pytest.approx(0.5)
    assert calibrator.calibrate(10_000.0) == 1.0
    assert calibrator.calibrate(-10_000.0) == 0.0


def test_platt_calibration_uses_scale_and_bias_not_raw_logit() -> None:
    calibrator = PlattCalibrator(scale=2.0, bias=1.0)

    # A raw logit below the 0.75 threshold can still map above it; the mapping,
    # not the raw value, must decide relevance.
    assert calibrator.calibrate(0.5) > 0.75
    assert calibrator.calibrate(-1.5) < 0.75


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_platt_calibration_rejects_invalid_scale(scale: float) -> None:
    with pytest.raises(RerankerValidationError):
        PlattCalibrator(scale=scale, bias=0.0)


@pytest.mark.parametrize("raw", [float("nan"), float("inf"), True, "0.5"])
def test_platt_calibration_rejects_invalid_raw_scores(raw: object) -> None:
    calibrator = PlattCalibrator(scale=1.0, bias=0.0)
    with pytest.raises(RerankerValidationError):
        calibrator.calibrate(raw)  # type: ignore[arg-type]


def test_fit_platt_scaling_returns_positive_scale_for_separable_data() -> None:
    logits = [-9.0, -8.0, -7.0, 1.0, 2.0, 3.0]
    labels = [0, 0, 0, 1, 1, 1]

    scale, bias = fit_platt_scaling(logits, labels)

    assert scale > 0.0
    assert math.isfinite(bias)
    assert scale > 0.0 and bias is not None


def test_fit_platt_scaling_rejects_degenerate_input() -> None:
    with pytest.raises(RerankerValidationError):
        fit_platt_scaling([1.0, 2.0], [1, 1])
    with pytest.raises(RerankerValidationError):
        fit_platt_scaling([1.0, 2.0], [0])
    with pytest.raises(RerankerValidationError):
        fit_platt_scaling([1.0, 2.0], [0, 2])
    with pytest.raises(RerankerValidationError):
        fit_platt_scaling([float("nan"), 2.0], [0, 1])
    with pytest.raises(RerankerValidationError):
        fit_platt_scaling([1.0], [1])


# ---------------------------------------------------------------------------
# Cross-Encoder reranker
# ---------------------------------------------------------------------------


def _reranker(model: object, scale: float = 1.0, bias: float = 0.0) -> CrossEncoderReranker:
    return CrossEncoderReranker(
        model=model,
        calibrator=PlattCalibrator(scale=scale, bias=bias),
        batch_size=4,
    )


def test_reranker_returns_raw_and_calibrated_scores_in_input_order() -> None:
    model = _FakeCrossEncoder([-4.0, 1.0])
    reranker = _reranker(model, scale=1.0, bias=0.0)

    scores = reranker.score_pairs(
        "Post about UPI cashback partnerships",
        ["Irrelevant automotive manifesto", "Payments checkout partnership manifesto"],
    )

    assert len(scores) == 2
    assert all(isinstance(score, RelevanceScore) for score in scores)
    assert scores[0].raw_score == pytest.approx(-4.0)
    assert scores[1].raw_score == pytest.approx(1.0)
    assert scores[0].calibrated_score < scores[1].calibrated_score
    assert 0.0 <= scores[0].calibrated_score <= 1.0
    assert 0.0 <= scores[1].calibrated_score <= 1.0
    # Pairs are (post text, manifesto) in that order.
    assert model.calls[0][0] == (
        "Post about UPI cashback partnerships",
        "Irrelevant automotive manifesto",
    )


def test_reranker_rejects_mismatched_score_count() -> None:
    reranker = _reranker(_FakeCrossEncoder([0.5]))

    with pytest.raises(RerankerValidationError):
        reranker.score_pairs("post", ["one", "two"])


@pytest.mark.parametrize("scores", [[float("nan")], [True], ["0.9"], [1.0, 2.0]])
def test_reranker_rejects_invalid_model_output(scores: list[object]) -> None:
    reranker = _reranker(_FakeCrossEncoder(scores))  # type: ignore[arg-type]

    with pytest.raises(RerankerValidationError):
        reranker.score_pairs("post", ["manifesto"])


@pytest.mark.parametrize("post_text", ["", "   ", None, 123])
def test_reranker_rejects_invalid_post_text(post_text: object) -> None:
    reranker = _reranker(_FakeCrossEncoder([0.0]))

    with pytest.raises(RerankerValidationError):
        reranker.score_pairs(post_text, ["manifesto"])  # type: ignore[arg-type]


def test_reranker_rejects_empty_or_non_string_candidates() -> None:
    reranker = _reranker(_FakeCrossEncoder([0.0]))

    with pytest.raises(RerankerValidationError):
        reranker.score_pairs("post", [])
    with pytest.raises(RerankerValidationError):
        reranker.score_pairs("post", [""])
    with pytest.raises(RerankerValidationError):
        reranker.score_pairs("post", "single string")  # type: ignore[arg-type]


def test_reranker_model_loader_failure_raises_domain_error() -> None:
    def _failing_loader(_name: str) -> object:
        raise RuntimeError("cannot download model from https://user:pass@example.com")

    reranker = CrossEncoderReranker(
        model_loader=_failing_loader,
        model_name="broken-model",
    )

    with pytest.raises(RerankerModelLoadError):
        reranker.score_pairs("post", ["manifesto"])


def test_reranker_inference_failure_raises_without_logging_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    reranker = _reranker(_BrokenCrossEncoder())
    secret_manifesto = "SECRET MANIFESTO TEXT should never appear in logs"

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(RerankerInferenceError):
            reranker.score_pairs("post", [secret_manifesto])

    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert secret_manifesto not in logs
    assert "boom with secret manifesto text" not in logs


def test_reranker_singleton_is_cached_and_resettable() -> None:
    reset_reranker()
    try:
        first = get_reranker()
        second = get_reranker()
        assert first is second
    finally:
        reset_reranker()

    assert get_reranker() is not first


def test_relevance_score_is_immutable() -> None:
    score = RelevanceScore(raw_score=1.0, calibrated_score=0.8)
    with pytest.raises(Exception):
        score.raw_score = 2.0  # type: ignore[misc]
