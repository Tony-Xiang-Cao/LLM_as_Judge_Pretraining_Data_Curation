"""Consistency calibration of multi-round judge output (paper Section 2.3).

A single judge call is noisy. We run the judge ``T`` times and aggregate:

* the calibrated score is the **per-attribute mean** across rounds, and
* a **consistency coefficient** ``c in [0, 1]`` summarises how much the judge
  agreed with itself. ``c`` later multiplies the fusion score so that unstable
  judgements are trusted less.

``c`` is ``1 - mean_attribute_dispersion``, where dispersion is the standard
deviation of each attribute across rounds, normalised by the scale. A judge
that returns identical scores every round gets ``c = 1``.
"""

from __future__ import annotations

from statistics import mean, pstdev
from typing import List

from .schema import ATTRIBUTES, CalibratedScores, JudgeOutput, JudgeScores, SCALE_MAX


def calibrate(rounds: List[JudgeOutput], scale_max: float = SCALE_MAX) -> CalibratedScores:
    """Aggregate ``T`` judge rounds into a single calibrated judgement.

    Args:
        rounds: one :class:`JudgeOutput` per judge call (``T >= 1``).
        scale_max: top of the rubric scale, used to normalise dispersion.

    Returns:
        A :class:`CalibratedScores` with mean scores and consistency in ``[0, 1]``.
    """
    if not rounds:
        raise ValueError("calibrate() requires at least one judge round")

    vectors = [r.scores.to_vector() for r in rounds]
    means = [mean(col) for col in zip(*vectors)]

    if len(rounds) == 1:
        consistency = 1.0
    else:
        # Population std per attribute, normalised to [0, 1] by scale_max.
        dispersions = [pstdev(col) / scale_max for col in zip(*vectors)]
        consistency = max(0.0, min(1.0, 1.0 - mean(dispersions)))

    calibrated = JudgeScores.from_vector(means)
    return CalibratedScores(
        scores=calibrated,
        consistency=consistency,
        n_rounds=len(rounds),
    )


def attribute_dispersion(rounds: List[JudgeOutput]) -> dict:
    """Per-attribute standard deviation across rounds (diagnostics)."""
    if len(rounds) < 2:
        return {a: 0.0 for a in ATTRIBUTES}
    vectors = [r.scores.to_vector() for r in rounds]
    return {a: pstdev(col) for a, col in zip(ATTRIBUTES, zip(*vectors))}
