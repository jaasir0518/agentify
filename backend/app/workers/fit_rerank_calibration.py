"""Fit candidate Platt coefficients for the Cross-Encoder reranker.

Run:
    python -m app.workers.fit_rerank_calibration

This is an offline development utility. It fits on the synthetic seed set in
``app/services/rerank_calibration_seed.py`` and prints **candidate** coefficients plus
their in-sample separation at the configured threshold.

The output is not calibration evidence and must not be treated as approval:
``RERANK_CALIBRATION_APPROVED`` defaults to false, so copying these numbers into an
environment does not enable recipient selection. Production calibration requires a
real labeled dataset, a held-out validation split, and the evidence described in
``docs/phase5-routing.md``.
"""

from __future__ import annotations

import logging

from app.core.config import get_settings
from app.services.embedding import build_post_embedding_text
from app.services.rerank_calibration_seed import SEED_LABELED_PAIRS
from app.services.reranking import (
    CrossEncoderReranker,
    RerankerError,
    fit_platt_scaling,
)

logger = logging.getLogger(__name__)


def main() -> int:
    """Fit and report Platt parameters for the committed seed calibration set."""
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()

    reranker = CrossEncoderReranker()
    raw_scores: list[float] = []
    labels: list[int] = []

    for title, content, manifesto, label in SEED_LABELED_PAIRS:
        post_text = build_post_embedding_text(title, content)
        try:
            score = reranker.score_pairs(post_text, [manifesto])[0]
        except RerankerError as exc:
            logger.error("Calibration scoring failed: %s", exc.__class__.__name__)
            return 1
        raw_scores.append(score.raw_score)
        labels.append(label)

    try:
        scale, bias = fit_platt_scaling(raw_scores, labels)
    except RerankerError as exc:
        logger.error("Platt fit failed: %s", exc.__class__.__name__)
        return 1

    import math

    threshold = settings.rerank_relevance_threshold
    probabilities = [
        1.0 / (1.0 + math.exp(-(scale * raw + bias))) for raw in raw_scores
    ]
    correct = sum(
        1
        for probability, label in zip(probabilities, labels)
        if (probability >= threshold) == bool(label)
    )

    logger.info(
        "Seed pairs=%s positives=%s (synthetic, not calibration evidence)",
        len(raw_scores),
        sum(labels),
    )
    logger.info("Candidate RERANK_PLATT_SCALE=%.6f", scale)
    logger.info("Candidate RERANK_PLATT_BIAS=%.6f", bias)
    logger.info(
        "In-sample threshold=%s correct=%s/%s (seed set only, not a benchmark)",
        threshold,
        correct,
        len(labels),
    )
    logger.info(
        "Not approval: recipient selection needs RERANK_CALIBRATION_APPROVED=true and "
        "RERANK_CALIBRATION_DATASET_REFERENCE set to a validated labeled dataset."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
