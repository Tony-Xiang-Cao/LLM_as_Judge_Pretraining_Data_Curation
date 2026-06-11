"""PanelJudge — a jury of diverse judges (PoLL pattern).

Verga et al. 2024 ("Replacing Judges with Juries") show a panel of smaller,
*diverse* judges is more accurate, less intra-model-biased, and cheaper than a
single large judge; Nemotron-CC (Su et al. 2024) ensembles three quality
classifiers the same way. ``PanelJudge`` generalises this repo's consistency
calibration from "one judge × T rounds" to "K judges × T rounds each": the
calibrated score is the mean across all members' rounds, and the consistency
coefficient now captures **inter-judge** (dis)agreement, which downstream code
already uses to down-weight unstable samples and (optionally) route them to
review.
"""

from __future__ import annotations

from typing import List, Sequence

from ..schema import JudgeOutput
from .base import Judge


class PanelJudge(Judge):
    """Aggregate several judge backends into one jury."""

    def __init__(self, judges: Sequence[Judge], rounds_per_judge: int = 1) -> None:
        if not judges:
            raise ValueError("PanelJudge needs at least one member judge")
        self.judges: List[Judge] = list(judges)
        self.rounds_per_judge = max(1, rounds_per_judge)
        self.name = "panel(" + ",".join(j.name for j in self.judges) + ")"

    def score_once(self, text: str, round_idx: int = 0) -> JudgeOutput:
        """Round ``r`` is served by member ``r % K`` (its own round counter
        advances every full pass), so ``score(text, T)`` interleaves members."""
        member = self.judges[round_idx % len(self.judges)]
        return member.score_once(text, round_idx // len(self.judges))

    def score(self, text: str, n_rounds: int = 1) -> List[JudgeOutput]:
        """Every member judges ``rounds_per_judge`` times (``n_rounds`` is
        interpreted as rounds per member when larger)."""
        per_member = max(self.rounds_per_judge, n_rounds)
        outputs: List[JudgeOutput] = []
        for r in range(per_member):
            for judge in self.judges:
                outputs.append(judge.score_once(text, r))
        return outputs
