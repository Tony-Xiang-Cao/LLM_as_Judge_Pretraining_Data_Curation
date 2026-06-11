"""Judge interface shared by every backend.

A *judge* maps text -> structured 0..5 scores over the five attributes. Each
concrete backend only implements :meth:`Judge.score_once`; the base class adds
multi-round sampling and consistency calibration for free.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from ..calibration import calibrate
from ..schema import CalibratedScores, JudgeOutput


class Judge(ABC):
    """Abstract judge backend."""

    #: Human-readable backend name, surfaced in logs and provenance.
    name: str = "judge"

    @abstractmethod
    def score_once(self, text: str, round_idx: int = 0) -> JudgeOutput:
        """Return one structured judgement. ``round_idx`` lets stochastic
        backends vary their sampling per round."""

    def score(self, text: str, n_rounds: int = 1) -> List[JudgeOutput]:
        """Return ``n_rounds`` independent judgements."""
        return [self.score_once(text, r) for r in range(max(1, n_rounds))]

    def judge(self, text: str, n_rounds: int = 1) -> CalibratedScores:
        """Score ``n_rounds`` times and return calibrated, consistency-weighted
        scores ready for fusion."""
        return calibrate(self.score(text, n_rounds))
