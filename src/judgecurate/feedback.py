"""Feedback-driven closed-loop threshold optimisation (paper Section 3.3).

After an initial screening, a sample of the filtered / reviewed / retained
data is checked against human labels (or a held-out validation set). The
resulting **feedback error** drives a threshold update:

    tau_{t+1} = tau_t + eta * (e_t - e*)            (paper Eq. threshold-update)

We instantiate this generic rule with a *directional* error signal so the two
thresholds move in the error-reducing direction:

* ``over_retain`` — fraction of validation items we **kept that should have
  been dropped** -> raise both thresholds (stricter).
* ``over_filter`` — fraction we **dropped that should have been kept** ->
  lower both thresholds (more lenient).

The loop is *guarded*: we re-curate the validation split after every step and
keep the configuration with the lowest validation error (early stopping),
which makes the closed loop a stable optimiser rather than a divergent one.
This realises the "judge -> screen -> feedback -> re-govern" cycle.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

from .schema import CurationConfig, Decision, FILTER, RETAIN, REVIEW, Sample

#: A function that curates samples under a config, returning one Decision each.
CurateFn = Callable[[CurationConfig, Sequence[Sample]], List[Decision]]


@dataclass
class FeedbackError:
    error: float          # overall disagreement rate e_t (1 - accuracy)
    over_retain: float    # kept-but-should-drop rate
    over_filter: float    # dropped-but-should-keep rate


@dataclass
class FeedbackResult:
    config: CurationConfig
    history: List[dict] = field(default_factory=list)
    initial_error: float = 0.0
    final_error: float = 0.0
    # Which calibration strategy produced the adopted config: "iterative"
    # (the eta-step threshold update) or "base_rate" (matching the validation
    # split's human-labelled class base rates). Recorded for honest attribution.
    strategy: str = "iterative"


def feedback_error(decisions: Sequence[Decision], gold_labels: Sequence[int]) -> FeedbackError:
    """Compute the overall and directional validation error."""
    n = len(decisions)
    if n == 0:
        return FeedbackError(0.0, 0.0, 0.0)
    wrong = over_retain = over_filter = 0
    for dec, gold in zip(decisions, gold_labels):
        if dec.label != gold:
            wrong += 1
        # "junk" = gold says drop/borderline; "good" = gold says keep.
        if dec.label == RETAIN and gold in (FILTER, REVIEW):
            over_retain += 1
        if dec.label == FILTER and gold in (RETAIN, REVIEW):
            over_filter += 1
    return FeedbackError(wrong / n, over_retain / n, over_filter / n)


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def step_config(config: CurationConfig, err: FeedbackError) -> CurationConfig:
    """Apply one proportional threshold update (paper Eq. threshold-update).

    Both thresholds move with the *directional* error
    ``over_retain - over_filter``: keeping junk pushes the whole band up
    (stricter), dropping good data pulls it down (more lenient). ``tau_high``
    additionally relaxes by ``eta * e*`` so a balanced-but-noisy signal does not
    ratchet the retain bar ever upward.
    """
    new = copy.deepcopy(config)
    eta = config.eta
    directional = err.over_retain - err.over_filter

    new.tau_high = config.tau_high + eta * (directional - config.target_error)
    new.tau_low = config.tau_low + eta * directional

    # Keep the thresholds ordered and inside a sane band.
    new.tau_high = _clip(new.tau_high, 0.10, 0.95)
    new.tau_low = _clip(new.tau_low, 0.02, new.tau_high - 0.02)
    return new


def run_feedback(
    config: CurationConfig,
    val_samples: Sequence[Sample],
    curate_fn: CurateFn,
    rounds: int = 8,
    gold_labels: Optional[Sequence[int]] = None,
) -> FeedbackResult:
    """Run the guarded closed loop and return the best configuration found.

    Args:
        config: starting governance parameters.
        val_samples: validation split (must carry ``gold_label`` unless
            ``gold_labels`` is given).
        curate_fn: maps ``(config, samples) -> [Decision]``.
        rounds: maximum feedback rounds.
        gold_labels: optional explicit gold labels (defaults to each sample's
            ``gold_label``).
    """
    if gold_labels is None:
        gold_labels = [s.gold_label for s in val_samples]
    if any(g is None for g in gold_labels):
        raise ValueError("run_feedback needs gold labels on the validation split")

    best = copy.deepcopy(config)
    decisions = curate_fn(best, val_samples)
    best_err = feedback_error(decisions, gold_labels)
    initial_error = best_err.error

    current = copy.deepcopy(config)
    cur_err = best_err
    history = [{"round": 0, "tau_low": current.tau_low, "tau_high": current.tau_high,
                "error": cur_err.error, "over_retain": cur_err.over_retain,
                "over_filter": cur_err.over_filter}]

    for t in range(1, rounds + 1):
        candidate = step_config(current, cur_err)
        cand_decisions = curate_fn(candidate, val_samples)
        cand_err = feedback_error(cand_decisions, gold_labels)
        history.append({"round": t, "tau_low": candidate.tau_low,
                        "tau_high": candidate.tau_high, "error": cand_err.error,
                        "over_retain": cand_err.over_retain,
                        "over_filter": cand_err.over_filter})

        # Guarded acceptance: keep the best-on-validation config (early stop).
        if cand_err.error <= best_err.error:
            best, best_err = copy.deepcopy(candidate), cand_err
        # Stop if we have driven error to / below target, or steps stop helping.
        if cand_err.error <= config.target_error:
            current, cur_err = candidate, cand_err
            break
        current, cur_err = candidate, cand_err

    return FeedbackResult(
        config=best,
        history=history,
        initial_error=initial_error,
        final_error=best_err.error,
    )
