from judgecurate.prompts import build_user_prompt, judge_json_schema
from judgecurate.schema import ATTRIBUTES
from judgecurate.taxonomy import PENALTY_KEYS, POSITIVE_KEYS, TAXONOMY, to_records


def test_taxonomy_covers_all_attributes():
    keys = [a.key for a in TAXONOMY]
    assert keys == ATTRIBUTES
    assert set(POSITIVE_KEYS) == set(ATTRIBUTES[:4])
    assert PENALTY_KEYS == ["risk"]


def test_each_attribute_has_full_anchor_scale():
    for a in TAXONOMY:
        assert sorted(a.anchors.keys()) == [0, 1, 2, 3, 4, 5]
        assert all(isinstance(v, str) and v for v in a.anchors.values())


def test_to_records_serialisable():
    recs = to_records()
    assert {r["key"] for r in recs} == set(ATTRIBUTES)
    assert all(r["scoring_range"] == "0-5" for r in recs)


def test_judge_schema_matches_taxonomy():
    schema = judge_json_schema()
    props = schema["properties"]
    for a in ATTRIBUTES:
        assert a in props and props[a]["type"] == "integer"
    assert "rationale" in props
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(ATTRIBUTES) | {"rationale"}


def test_build_user_prompt_truncates():
    long = "word " * 5000
    out = build_user_prompt(long, max_chars=100)
    assert "[…]" in out and "<sample>" in out
