import os
import tempfile

from judgecurate.judges import HeuristicJudge, get_judge
from judgecurate.judges.cached import CachedJudge
from judgecurate.lexicons import RISK_MARKERS
from judgecurate.schema import ATTRIBUTES


def test_heuristic_deterministic_noise_free():
    j = HeuristicJudge(noise=0.0)
    a = j.score_once("The protein was characterised in 1990 and measured at 42 units.")
    b = j.score_once("The protein was characterised in 1990 and measured at 42 units.")
    assert a.scores.to_vector() == b.scores.to_vector()


def test_heuristic_detects_knowledge():
    j = HeuristicJudge(noise=0.0)
    rich = ("The enzyme was characterised in 1991 and measured at 12 units. "
            "According to the study, the gravity constant equals 9 units. "
            "The genome was mapped in 2003 with 20 markers.")
    poor = "anyway it was a nice day and people walked around the area a lot ok"
    assert j.score_once(rich).scores.knowledge_density > j.score_once(poor).scores.knowledge_density


def test_heuristic_detects_risk():
    j = HeuristicJudge(noise=0.0)
    risky = f"Great article. {RISK_MARKERS[0]}. {RISK_MARKERS[1]}. {RISK_MARKERS[2]}."
    safe = "The theorem describes a stable mathematical relationship between two values."
    assert j.score_once(risky).scores.risk > j.score_once(safe).scores.risk


def test_heuristic_detects_truncation():
    j = HeuristicJudge(noise=0.0)
    full = "The system works as follows. It processes inputs. It returns outputs cleanly."
    cut = "The system works as follows [truncated] ...continued read more"
    assert (j.score_once(full).scores.semantic_completeness
            > j.score_once(cut).scores.semantic_completeness)


def test_calibrated_consistency_with_noise():
    j = HeuristicJudge(noise=0.5)
    c = j.judge("The molecule was measured at 5 units in 1999.", n_rounds=4)
    assert 0.0 <= c.consistency <= 1.0
    assert c.n_rounds == 4
    for a in ATTRIBUTES:
        assert 0.0 <= getattr(c.scores, a) <= 5.0


def test_get_judge_factory():
    assert isinstance(get_judge("heuristic"), HeuristicJudge)


def test_cached_judge_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cache.jsonl")
        cj = CachedJudge(HeuristicJudge(noise=0.0), path)
        first = cj.score_once("The vaccine was developed in 2020.", 0)
        assert os.path.exists(path)
        # read-only reload hits the cache, no inner call needed
        ro = CachedJudge(HeuristicJudge(noise=0.0), path, read_only=True)
        second = ro.score_once("The vaccine was developed in 2020.", 0)
        assert first.scores.to_vector() == second.scores.to_vector()
