"""Prompt template and JSON schema for the LLM-as-Judge (paper Section 2.2).

The judge is asked to return a small JSON object with one integer ``0..5`` per
attribute plus a one-line rationale. We build both the human-readable rubric
and the machine-enforced JSON schema from :mod:`judgecurate.taxonomy`, so the
instructions the model reads and the schema it is constrained to always agree.
"""

from __future__ import annotations

from typing import Dict

from .taxonomy import TAXONOMY


def build_rubric() -> str:
    """Render the anchored rubric as instruction text."""
    lines = []
    for a in TAXONOMY:
        polarity = " (PENALTY: higher = worse)" if a.polarity == "penalty" else ""
        lines.append(f"- {a.name} -> `{a.judge_field}` (0-5){polarity}: {a.definition}")
        for level in range(6):
            lines.append(f"    {level} = {a.anchors[level]}")
    return "\n".join(lines)


SYSTEM_PROMPT = f"""You are a meticulous data-curation judge for large language model \
pretraining corpora. You score a single text sample on five knowledge attributes, \
each on an integer scale from 0 to 5, then return a compact JSON object.

Score independently and calibrate to the anchors below. Do not reward length, \
fluency, or confident tone on their own. Penalise truncated, off-topic, or unsafe \
text. Output ONLY the JSON object.

Rubric:
{build_rubric()}
"""

USER_TEMPLATE = """Score the following text sample.

<sample>
{text}
</sample>

Return JSON with integer fields: knowledge_density, domain_relevance, factuality, \
semantic_completeness, risk (each 0-5), and a short string field `rationale`."""


def build_user_prompt(text: str, max_chars: int = 8000) -> str:
    """Render the user turn for one sample (truncating only very long inputs)."""
    snippet = text if len(text) <= max_chars else text[:max_chars] + " […]"
    return USER_TEMPLATE.format(text=snippet)


# JSON schema for structured output. Note: the Structured Outputs feature does
# not enforce numeric min/max, so we describe the 0..5 range here and clamp in
# code (see judgecurate.schema.JudgeScores).
def judge_json_schema() -> Dict[str, object]:
    properties: Dict[str, object] = {}
    for a in TAXONOMY:
        properties[a.judge_field] = {
            "type": "integer",
            "description": f"{a.name} score, 0-5. {a.definition}",
        }
    properties["rationale"] = {
        "type": "string",
        "description": "One sentence justifying the scores.",
    }
    required = [a.judge_field for a in TAXONOMY] + ["rationale"]
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }
