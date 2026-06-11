"""Multi-dimensional score fusion and the risk-penalised governance score.

Implements paper Section 3.1:

* **Fusion score** (Eq. fusion):
  ``F_i = c_i * sum_j w_j * a_hat_ij``
  where ``a_hat_ij`` is attribute ``j`` of sample ``i`` normalised to
  ``[0, 1]``, ``w_j`` are the (renormalised) attribute weights, and ``c_i`` is
  the consistency-calibration coefficient.

* **Comprehensive governance score** (Eq. comprehensive):
  ``S_i = F_i - lambda * r_hat_i``
  where ``r_hat_i`` is the normalised risk and ``lambda`` the penalty
  coefficient.

Both ``F_i`` and the positive part of ``S_i`` live in ``[0, 1]``; ``S_i`` can
go slightly negative for high-risk samples, which is fine — the decision rule
only compares against thresholds.
"""

from __future__ import annotations

from typing import Tuple

from .schema import (
    CalibratedScores,
    CurationConfig,
    JudgeScores,
    POSITIVE_ATTRIBUTES,
    RISK_ATTRIBUTE,
)


def normalize_attr(value: float, scale_max: float) -> float:
    """Map an anchored ``0..scale_max`` score to ``[0, 1]``."""
    if scale_max <= 0:
        return 0.0
    return max(0.0, min(1.0, value / scale_max))


def fusion_score(scores: JudgeScores, consistency: float, config: CurationConfig) -> float:
    """Compute the consistency-weighted fusion score ``F_i`` in ``[0, 1]``."""
    weights = config.normalized_weights()
    weighted = 0.0
    for attr in POSITIVE_ATTRIBUTES:
        a_hat = normalize_attr(getattr(scores, attr), config.scale_max)
        weighted += weights[attr] * a_hat
    return consistency * weighted


def comprehensive_score(scores: JudgeScores, consistency: float, config: CurationConfig) -> Tuple[float, float, float]:
    """Compute ``(F_i, S_i, r_hat_i)``.

    Returns the fusion score, the risk-penalised comprehensive score, and the
    normalised risk (handy for the decision's safety gate).
    """
    fusion = fusion_score(scores, consistency, config)
    risk_norm = normalize_attr(getattr(scores, RISK_ATTRIBUTE), config.scale_max)
    comprehensive = fusion - config.lambda_risk * risk_norm
    return fusion, comprehensive, risk_norm


def fuse(calibrated: CalibratedScores, config: CurationConfig) -> Tuple[float, float, float]:
    """Convenience wrapper over a :class:`CalibratedScores` object."""
    return comprehensive_score(calibrated.scores, calibrated.consistency, config)
