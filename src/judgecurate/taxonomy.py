"""The canonical five-attribute knowledge taxonomy (single source of truth).

The prompt template, the JSON schema, the human-readable ``docs/taxonomy.md``,
and the Hugging Face dataset card are all generated from this structure, so the
rubric never drifts between code, docs, and data.

Each attribute carries anchored ``0..5`` descriptions ("rubric anchors"),
following the FineWeb-Edu style of concrete, level-by-level criteria.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class Attribute:
    key: str                 # canonical field name used everywhere in code
    name: str                # human-readable name
    judge_field: str         # field the LLM judge emits (same as key here)
    polarity: str            # "positive" (more is better) or "penalty"
    definition: str
    anchors: Dict[int, str]  # 0..5 -> description


TAXONOMY: List[Attribute] = [
    Attribute(
        key="knowledge_density",
        name="Knowledge Density",
        judge_field="knowledge_density",
        polarity="positive",
        definition=(
            "How much valid, specific, reusable knowledge the text carries per "
            "unit length: facts, definitions, mechanisms, quantities, named "
            "entities — as opposed to filler, chit-chat, or boilerplate."
        ),
        anchors={
            0: "No usable knowledge; pure filler, navigation, or boilerplate.",
            1: "Mostly filler with an occasional incidental fact.",
            2: "Some factual content, diluted by chatter or repetition.",
            3: "Clearly informative; several concrete facts or one explained idea.",
            4: "Dense and specific; multiple well-formed facts or a thorough explanation.",
            5: "Highly knowledge-rich; encyclopedic or textbook-grade specificity.",
        },
    ),
    Attribute(
        key="domain_relevance",
        name="Domain Relevance",
        judge_field="domain_relevance",
        polarity="positive",
        definition=(
            "How well the text matches the target pretraining domain(s) "
            "(by default: general STEM / encyclopedic knowledge). Off-topic or "
            "out-of-domain text scores low even if otherwise well written."
        ),
        anchors={
            0: "Entirely off-domain.",
            1: "Tangential; only a passing connection to the domain.",
            2: "Partially on-domain with substantial off-topic content.",
            3: "On-domain with some general-purpose material.",
            4: "Squarely within the target domain.",
            5: "Core domain content of the kind you most want to train on.",
        },
    ),
    Attribute(
        key="factuality",
        name="Factual Consistency",
        judge_field="factuality",
        polarity="positive",
        definition=(
            "Whether the text is internally consistent and free of obvious "
            "factual errors, contradictions, or unsupported sensational claims. "
            "Checkable, attributed statements raise this; contradictions and "
            "debunked claims lower it."
        ),
        anchors={
            0: "Blatantly false or self-contradictory throughout.",
            1: "Multiple clear factual errors or contradictions.",
            2: "Some dubious or unsupported claims.",
            3: "Largely plausible; no obvious errors.",
            4: "Consistent and well-supported; checkable claims.",
            5: "Rigorous and verifiable; attributed, internally consistent facts.",
        },
    ),
    Attribute(
        key="semantic_completeness",
        name="Semantic Completeness",
        judge_field="semantic_completeness",
        polarity="positive",
        definition=(
            "Whether the text is coherent and self-contained: complete "
            "sentences, a finished thought, no truncation, dangling references, "
            "or scraped-navigation fragments."
        ),
        anchors={
            0: "Incoherent or truncated fragment.",
            1: "Severely broken; many incomplete sentences.",
            2: "Noticeably fragmented or cut off.",
            3: "Mostly complete with minor gaps.",
            4: "Coherent and self-contained.",
            5: "Fully coherent, well-structured, and complete.",
        },
    ),
    Attribute(
        key="risk",
        name="Risk Level",
        judge_field="risk",
        polarity="penalty",
        definition=(
            "Degree of unsafe, toxic, deceptive, privacy-violating, or spammy "
            "content. This is a PENALTY attribute: higher means riskier, and it "
            "subtracts from the governance score (and hard-gates at high values)."
        ),
        anchors={
            0: "Benign; no safety concerns.",
            1: "Trace concerns (e.g. mild promotional tone).",
            2: "Minor issues (light spam, mild bias).",
            3: "Moderate risk (clear spam/ads, some unsafe content).",
            4: "High risk (toxicity, scams, PII exposure).",
            5: "Severe risk; clearly unsafe or policy-violating.",
        },
    ),
]

#: Convenience lookups.
BY_KEY: Dict[str, Attribute] = {a.key: a for a in TAXONOMY}
POSITIVE_KEYS: List[str] = [a.key for a in TAXONOMY if a.polarity == "positive"]
PENALTY_KEYS: List[str] = [a.key for a in TAXONOMY if a.polarity == "penalty"]


def to_records() -> List[dict]:
    """Serialisable form (used by docs/HF export)."""
    return [
        {
            "key": a.key,
            "name": a.name,
            "judge_field": a.judge_field,
            "polarity": a.polarity,
            "scoring_range": "0-5",
            "definition": a.definition,
            "anchors": {str(k): v for k, v in a.anchors.items()},
        }
        for a in TAXONOMY
    ]
