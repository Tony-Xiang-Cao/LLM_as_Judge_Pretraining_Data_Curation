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


# --- OpenAI-compatible backend (fake client, no SDK required) -------------- #

class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeResponse(self.content)


class _FakeOpenAIClient:
    def __init__(self, content):
        self.chat = type("Chat", (), {})()
        self.chat.completions = _FakeCompletions(content)


def test_openai_compatible_judge_parses_structured_output():
    from judgecurate.judges.openai_compat import OpenAICompatibleJudge

    payload = ('{"knowledge_density": 4, "domain_relevance": 3, "factuality": 5, '
               '"semantic_completeness": 4, "risk": 0, "rationale": "dense, safe"}')
    client = _FakeOpenAIClient(payload)
    j = OpenAICompatibleJudge(model="any-model", client=client)
    out = j.score_once("The enzyme was characterised in 1991.")
    assert out.scores.knowledge_density == 4
    assert out.scores.risk == 0
    assert out.rationale == "dense, safe"
    call = client.chat.completions.calls[0]
    assert call["response_format"]["type"] == "json_schema"


def test_openai_compatible_judge_strips_code_fences():
    from judgecurate.judges.openai_compat import OpenAICompatibleJudge

    payload = ('```json\n{"knowledge_density": 2, "domain_relevance": 2, "factuality": 2, '
               '"semantic_completeness": 2, "risk": 1, "rationale": "ok"}\n```')
    j = OpenAICompatibleJudge(client=_FakeOpenAIClient(payload), response_format="none")
    out = j.score_once("some text")
    assert out.scores.risk == 1


def test_get_judge_openai_aliases():
    from judgecurate.judges.openai_compat import OpenAICompatibleJudge

    fake = _FakeOpenAIClient("{}")
    for alias in ("openai", "gpt", "vllm", "ollama"):
        j = get_judge(alias, client=fake)
        assert isinstance(j, OpenAICompatibleJudge)
