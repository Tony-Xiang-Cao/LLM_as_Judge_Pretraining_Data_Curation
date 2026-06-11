"""Calibration, fusion, and decision (the core math)."""

import pytest

from judgecurate.calibration import calibrate
from judgecurate.decision import decide, retention_weight
from judgecurate.fusion import comprehensive_score, fusion_score, normalize_attr
from judgecurate.schema import (
    CurationConfig,
    FILTER,
    JudgeOutput,
    JudgeScores,
    RETAIN,
    REVIEW,
)


def _out(**kw):
    return JudgeOutput(scores=JudgeScores(**kw))


# -- calibration ----------------------------------------------------------- #

def test_calibrate_single_round_full_consistency():
    c = calibrate([_out(knowledge_density=4)])
    assert c.consistency == 1.0 and c.n_rounds == 1
    assert c.scores.knowledge_density == 4


def test_calibrate_identical_rounds():
    c = calibrate([_out(factuality=3)] * 3)
    assert c.consistency == 1.0
    assert c.scores.factuality == 3


def test_calibrate_varying_rounds_lowers_consistency():
    rounds = [_out(knowledge_density=0), _out(knowledge_density=5)]
    c = calibrate(rounds)
    assert c.scores.knowledge_density == pytest.approx(2.5)
    assert 0.0 <= c.consistency < 1.0


def test_calibrate_requires_rounds():
    with pytest.raises(ValueError):
        calibrate([])


# -- fusion ---------------------------------------------------------------- #

def test_normalize_attr():
    assert normalize_attr(5, 5) == 1.0
    assert normalize_attr(0, 5) == 0.0
    assert normalize_attr(2.5, 5) == 0.5


def test_fusion_bounds_and_monotonicity():
    cfg = CurationConfig()
    low = fusion_score(JudgeScores(), 1.0, cfg)
    high = fusion_score(JudgeScores(5, 5, 5, 5, 0), 1.0, cfg)
    assert 0.0 <= low <= high <= 1.0
    assert high == pytest.approx(1.0)


def test_consistency_scales_fusion():
    cfg = CurationConfig()
    s = JudgeScores(4, 4, 4, 4, 0)
    assert fusion_score(s, 0.5, cfg) == pytest.approx(0.5 * fusion_score(s, 1.0, cfg))


def test_risk_penalty_reduces_score():
    cfg = CurationConfig()
    _, s_norisk, _ = comprehensive_score(JudgeScores(4, 4, 4, 4, 0), 1.0, cfg)
    _, s_risk, r = comprehensive_score(JudgeScores(4, 4, 4, 4, 5), 1.0, cfg)
    assert r == 1.0
    assert s_risk == pytest.approx(s_norisk - cfg.lambda_risk)


# -- decision -------------------------------------------------------------- #

def test_risk_gate_filters_even_high_quality():
    cfg = CurationConfig()
    d = decide(JudgeScores(5, 5, 5, 5, 5), 1.0, cfg)
    assert d.label == FILTER and "risk gate" in d.reason


def test_high_quality_retained():
    assert decide(JudgeScores(5, 5, 5, 5, 0), 1.0, CurationConfig()).label == RETAIN


def test_low_quality_filtered():
    assert decide(JudgeScores(0, 0, 1, 0, 0), 1.0, CurationConfig()).label == FILTER


def test_boundary_reviewed():
    cfg = CurationConfig(tau_low=0.2, tau_high=0.8)
    # mid-range score with no risk -> review
    d = decide(JudgeScores(3, 3, 3, 3, 0), 1.0, cfg)
    assert d.label == REVIEW


def test_retention_weight_zero_when_risky():
    assert retention_weight(0.8, 1.0) == 0.0
    assert retention_weight(0.8, 0.0) == pytest.approx(0.8)


def test_confidence_gate_escalates_unstable_samples():
    cfg = CurationConfig(min_consistency=0.7)
    good = JudgeScores(5, 5, 5, 5, 0)
    # stable -> retained; unstable -> escalated to review despite a high score
    assert decide(good, 0.95, cfg).label == RETAIN
    d = decide(good, 0.4, cfg)
    assert d.label == REVIEW and "confidence gate" in d.reason
    # the risk gate still outranks the confidence gate
    risky = JudgeScores(5, 5, 5, 5, 5)
    assert decide(risky, 0.4, cfg).label == FILTER


def test_confidence_gate_off_by_default():
    assert CurationConfig().min_consistency == 0.0
    # With the gate off, a c=0.5 sample is decided normally (S = 0.5 -> retain);
    # the same sample is escalated when a gate of 0.7 is set.
    scores = JudgeScores(5, 5, 5, 5, 0)
    assert decide(scores, 0.5, CurationConfig()).label == RETAIN
    assert decide(scores, 0.5, CurationConfig(min_consistency=0.7)).label == REVIEW
