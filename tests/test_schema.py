from judgecurate.schema import (
    ATTRIBUTES,
    CurationConfig,
    Decision,
    FILTER,
    JudgeScores,
    RETAIN,
    Sample,
)


def test_judge_scores_clamp():
    s = JudgeScores(knowledge_density=9, risk=-3, factuality=2.5)
    assert s.knowledge_density == 5.0
    assert s.risk == 0.0
    assert s.factuality == 2.5


def test_from_dict_aliases_and_extra_keys():
    s = JudgeScores.from_dict(
        {"density": 4, "relevance": 3, "factual": 5, "completeness": 2,
         "risk_level": 1, "rationale": "ignored"}
    )
    assert s.knowledge_density == 4 and s.domain_relevance == 3
    assert s.factuality == 5 and s.semantic_completeness == 2 and s.risk == 1


def test_to_vector_order():
    s = JudgeScores.from_vector([1, 2, 3, 4, 5])
    assert s.to_vector() == [1, 2, 3, 4, 5]
    assert list(s.to_dict().keys()) == ATTRIBUTES


def test_normalized_weights_sum_to_one():
    w = CurationConfig().normalized_weights()
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert set(w) == set(ATTRIBUTES[:4])


def test_config_roundtrip():
    cfg = CurationConfig(tau_low=0.1, tau_high=0.9)
    assert CurationConfig.from_dict(cfg.to_dict()).tau_low == 0.1


def test_decision_label_name():
    assert Decision(RETAIN, 0.6, 0.6, 0.5).label_name == "retain"
    assert Decision(FILTER, 0.1, 0.1, 0.0).label_name == "filter"


def test_sample_from_dict_ignores_unknown():
    s = Sample.from_dict({"id": "x", "text": "hi", "source": "web", "junk": 1})
    assert s.id == "x" and s.source == "web"
