"""Keep / review / filter decision and retention weighting (paper Section 3.2).

Decision rule (Eq. filtering), evaluated in this order:

1. **Safety gate** — if normalised risk ``>= tau_risk`` the sample is filtered
   regardless of how knowledge-rich it is.
2. **Confidence gate** (optional) — if the judge's consistency is below
   ``min_consistency`` the sample is escalated to review instead of being
   auto-decided (selective prediction; Trust-or-Escalate, ICLR 2025).
3. **Retain** — else if ``S_i >= tau_high`` the sample is kept.
4. **Filter** — else if ``S_i <= tau_low`` the sample is dropped.
5. **Review** — otherwise the sample is a boundary case for human review /
   down-weighted retention.

Retention weight (Eq. weight): ``u_i = max(0, S_i) * (1 - r_hat_i)`` — higher
means a sample is more valuable to keep, and is used to prioritise / re-weight
the retained corpus.
"""

from __future__ import annotations

from .fusion import comprehensive_score
from .schema import (
    CalibratedScores,
    CurationConfig,
    Decision,
    FILTER,
    JudgeScores,
    RETAIN,
    REVIEW,
)


def retention_weight(comprehensive: float, risk_norm: float) -> float:
    """Priority weight ``u_i`` for a (would-be) retained sample."""
    return max(0.0, comprehensive) * (1.0 - risk_norm)


def decide(scores: JudgeScores, consistency: float, config: CurationConfig) -> Decision:
    """Turn calibrated judge scores into a full :class:`Decision`."""
    fusion, comprehensive, risk_norm = comprehensive_score(scores, consistency, config)
    u = retention_weight(comprehensive, risk_norm)

    if risk_norm >= config.tau_risk:
        label, reason = FILTER, f"risk gate (r_hat={risk_norm:.2f} >= {config.tau_risk:.2f})"
    elif consistency < config.min_consistency:
        # Selective prediction: the judge is too unstable on this sample to
        # auto-decide — escalate to human review (Trust-or-Escalate pattern).
        label, reason = REVIEW, (
            f"confidence gate (c={consistency:.2f} < {config.min_consistency:.2f})"
        )
    elif comprehensive >= config.tau_high:
        label, reason = RETAIN, f"S={comprehensive:.2f} >= tau_high={config.tau_high:.2f}"
    elif comprehensive <= config.tau_low:
        label, reason = FILTER, f"S={comprehensive:.2f} <= tau_low={config.tau_low:.2f}"
    else:
        label, reason = REVIEW, f"tau_low < S={comprehensive:.2f} < tau_high"

    return Decision(
        label=label,
        fusion=fusion,
        score=comprehensive,
        retention_weight=u,
        consistency=consistency,
        risk_norm=risk_norm,
        reason=reason,
    )


def decide_calibrated(calibrated: CalibratedScores, config: CurationConfig) -> Decision:
    """Convenience wrapper over a :class:`CalibratedScores` object."""
    return decide(calibrated.scores, calibrated.consistency, config)
