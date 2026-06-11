"""End-to-end curation pipeline (paper Figure 1).

``CurationPipeline`` chains the whole governance closed loop:

    judge -> consistency calibration -> multi-dimensional fusion
          -> risk-penalised decision -> (optional) feedback threshold update

Judging is the expensive step, so we judge each sample once, cache the
calibrated scores, and re-run only the cheap decision rule when the feedback
loop searches over thresholds. That makes the closed loop fast and ensures the
"+feedback" variant differs from the base judge *only* in its thresholds.
"""

from __future__ import annotations

import copy
from typing import List, Optional, Sequence

from .decision import decide_calibrated
from .feedback import FeedbackResult, feedback_error, run_feedback
from .fusion import comprehensive_score
from .judges.base import Judge
from .judges.heuristic import HeuristicJudge
from .schema import CalibratedScores, CurationConfig, Decision, FILTER, RETAIN, Sample
from .utils import quantile


class CurationPipeline:
    def __init__(self, judge: Optional[Judge] = None, config: Optional[CurationConfig] = None):
        self.judge = judge or HeuristicJudge()
        self.config = config or CurationConfig()

    # -- judging ----------------------------------------------------------- #
    def judge_samples(self, samples: Sequence[Sample]) -> List[CalibratedScores]:
        """Run the judge (with ``config.n_rounds``) over every sample once."""
        return [self.judge.judge(s.text, self.config.n_rounds) for s in samples]

    def decide_from_calibrated(
        self, calibrated: Sequence[CalibratedScores], config: Optional[CurationConfig] = None,
    ) -> List[Decision]:
        cfg = config or self.config
        return [decide_calibrated(c, cfg) for c in calibrated]

    # -- one-shot curation ------------------------------------------------- #
    def curate(self, samples: Sequence[Sample]) -> List[Decision]:
        calibrated = self.judge_samples(samples)
        return self.decide_from_calibrated(calibrated, self.config)

    def curate_text(self, text: str) -> Decision:
        calibrated = self.judge.judge(text, self.config.n_rounds)
        return decide_calibrated(calibrated, self.config)

    # -- feedback closed loop ---------------------------------------------- #
    def fit_feedback(self, val_samples: Sequence[Sample], rounds: int = 8) -> FeedbackResult:
        """Tune thresholds on a labelled validation split and adopt the best.

        Judges the validation split once, then runs the guarded threshold search
        over the cached calibrated scores. Updates ``self.config`` in place.
        """
        calibrated = self.judge_samples(val_samples)

        def curate_fn(config: CurationConfig, samples: Sequence[Sample]) -> List[Decision]:
            # samples is val_samples; decisions come from the cached scores.
            return self.decide_from_calibrated(calibrated, config)

        result = run_feedback(self.config, val_samples, curate_fn, rounds=rounds)

        # Robust alternative: base-rate calibration. Set the thresholds so the
        # judge's filter/retain proportions match the human-validated base rates
        # on this split. Because class base rates are stable across splits, this
        # transfers better than a thresholds-overfit hill climb. We keep whichever
        # of {iterative result, base-rate calibration} has lower validation error.
        gold = [s.gold_label for s in val_samples]
        br_cfg = self._base_rate_config(calibrated, gold)
        br_err = feedback_error(self.decide_from_calibrated(calibrated, br_cfg), gold).error
        if br_err < result.final_error:
            result.config = br_cfg
            result.final_error = br_err
            result.strategy = "base_rate"

        self.config = result.config
        return result

    def _base_rate_config(
        self, calibrated: Sequence[CalibratedScores], gold_labels: Sequence[int],
    ) -> CurationConfig:
        cfg = copy.deepcopy(self.config)
        scores = sorted(
            comprehensive_score(c.scores, c.consistency, cfg)[1] for c in calibrated
        )
        n = max(1, len(gold_labels))
        filter_rate = sum(1 for g in gold_labels if g == FILTER) / n
        retain_rate = sum(1 for g in gold_labels if g == RETAIN) / n
        tau_low = quantile(scores, filter_rate)
        tau_high = quantile(scores, 1.0 - retain_rate)
        cfg.tau_low = max(0.02, min(tau_low, 0.93))
        cfg.tau_high = max(cfg.tau_low + 0.02, min(tau_high, 0.95))
        return cfg
