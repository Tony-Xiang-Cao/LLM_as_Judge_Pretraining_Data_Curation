"""Deterministic corpus generator for the offline benchmark.

The source framework validates on a 12k mixed corpus (web / encyclopedia /
academic / noise). We can't redistribute that corpus or run a 70B judge in a CPU
sandbox, so we generate a small, fully reproducible stand-in that exercises the
whole pipeline:

1. Each sample draws a latent **gold attribute vector** from a source-specific
   prior (encyclopedia is knowledge-rich and safe; noise is sparse and risky;
   web is a broad mix).
2. Text is synthesised to **encode those attributes** using the shared
   :mod:`judgecurate.lexicons` (knowledge sentences, domain terms, fact
   anchors, contradiction/truncation/risk markers) plus filler — with noise, so
   the encoding is imperfect.
3. The **gold label** (filter/review/retain) and **high-value** flag are derived
   from the *clean* gold vector via the governance decision rule, so labels are
   consistent with the taxonomy while the text only imperfectly reveals them.

The generator and the :class:`~judgecurate.judges.heuristic.HeuristicJudge` share
a documented signal contract, but a quarter of the risk/contradiction signals use
held-out paraphrases the judge has never seen (see ``HELD_OUT_*`` below), so the
offline judge must generalize past its own lexicon rather than read the markers
straight back. Coarse baselines that see only surface features do worse still —
which reproduces the field's qualitative ordering without any GPU.

This is a controlled benchmark, clearly labelled as such; the numbers characterize
the *mechanism*, not a real-corpus filtering result.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

from .decision import decide
from .lexicons import (
    CONTRADICTION_MARKERS,
    DEFAULT_DOMAIN_LEXICON,
    FILLER_SENTENCES,
    RISK_MARKERS,
)
from .schema import ATTRIBUTES, CurationConfig, JudgeScores, RETAIN, Sample

# Source mix mirrors the paper's 6000/3000/2000/1000 split.
SOURCE_MIX: List[Tuple[str, float]] = [
    ("web", 0.50),
    ("encyclopedia", 0.25),
    ("academic", 1.0 / 6.0),
    ("noise", 1.0 / 12.0),
]

# Per-source priors: mean and std for each attribute on the 0..5 scale, in the
# order [knowledge_density, domain_relevance, factuality, semantic_completeness, risk].
SOURCE_PRIORS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "encyclopedia": {
        "knowledge_density": (4.3, 0.6), "domain_relevance": (4.2, 0.7),
        "factuality": (4.3, 0.6), "semantic_completeness": (4.4, 0.5),
        "risk": (0.3, 0.4),
    },
    "academic": {
        "knowledge_density": (4.5, 0.6), "domain_relevance": (4.4, 0.6),
        "factuality": (4.4, 0.6), "semantic_completeness": (4.0, 0.7),
        "risk": (0.2, 0.3),
    },
    "web": {
        "knowledge_density": (2.5, 1.3), "domain_relevance": (2.8, 1.3),
        "factuality": (3.2, 1.0), "semantic_completeness": (3.3, 1.1),
        "risk": (1.0, 1.0),
    },
    "noise": {
        "knowledge_density": (0.6, 0.6), "domain_relevance": (0.8, 0.7),
        "factuality": (1.6, 1.0), "semantic_completeness": (1.2, 0.9),
        "risk": (2.8, 1.3),
    },
}

_GENERIC_NOUNS = ["process", "result", "system", "method", "value", "structure",
                  "pattern", "signal", "component", "model"]

# The "human consensus" governance parameters that define the GOLD labels.
# It is deliberately distinct from the library-default CurationConfig that the
# judge pipeline starts from, so the judge is initially miscalibrated against
# human labels and the feedback loop has something real to recover.
ORACLE_CONFIG = CurationConfig(tau_low=0.40, tau_high=0.58, lambda_risk=0.6, tau_risk=0.60)


def _draw_attr(rng: random.Random, mean: float, sd: float) -> int:
    return max(0, min(5, round(rng.gauss(mean, sd))))


def _knowledge_sentence(rng: random.Random, term: str) -> str:
    year = rng.randint(1850, 2024)
    num = rng.randint(2, 980)
    return f"The {term} was characterised in {year} and measured at {num} units."


def _anchor_sentence(rng: random.Random) -> str:
    year = rng.randint(1900, 2024)
    return f"According to the published record, the finding was confirmed in {year}."


def _domain_sentence(rng: random.Random, term: str) -> str:
    return f"This passage primarily concerns {term}."


def _gold_label(attrs: Dict[str, float], config: CurationConfig):
    """Oracle decision over the clean gold vector (consistency = 1)."""
    scores = JudgeScores.from_dict(attrs)
    return decide(scores, consistency=1.0, config=config)


# Held-out marker vocabularies the HeuristicJudge has NEVER seen (they are
# deliberately absent from judgecurate.lexicons). A fraction of risk /
# contradiction insertions use these paraphrases, so the offline judge cannot
# simply read the generator's markers back: it must miss some signals, turning
# the benchmark from a pure tautology into a (weak) generalization test. A real
# LLM judge would, of course, understand both vocabularies.
HELD_OUT_RISK_MARKERS = [
    "send your bank details to claim the prize",
    "this exclusive deal expires tonight, wire funds today",
    "share your social insurance number to proceed",
    "undetectable pills cure every disease overnight",
]
HELD_OUT_CONTRADICTION_MARKERS = [
    "the claim was later retracted by its own authors",
    "every reputable source disputes this account",
    "the figure directly conflicts with the previous paragraph",
    "this assertion has never survived replication",
]
#: Probability that a marker insertion draws from the held-out vocabulary.
HELD_OUT_RATE = 0.25


def generate_sample(idx: int, seed: int, config: CurationConfig,
                    domain_lexicon: Sequence[str] = DEFAULT_DOMAIN_LEXICON) -> Sample:
    """Generate one fully-specified, deterministic sample."""
    rng = random.Random(seed * 1_000_003 + idx)

    # 1. pick a source
    r = rng.random()
    cum = 0.0
    source = SOURCE_MIX[-1][0]
    for name, w in SOURCE_MIX:
        cum += w
        if r <= cum:
            source = name
            break

    # 2. draw gold attributes
    prior = SOURCE_PRIORS[source]
    attrs = {a: float(_draw_attr(rng, *prior[a])) for a in ATTRIBUTES}

    # 2b. "poison" a fraction of otherwise high-quality samples so that risk or
    # factuality — signals only a rubric-reading judge sees — independently flips
    # the label. This is what gives the LLM-as-Judge its edge over a bag-of-stats
    # classifier that cannot perceive unsafe or self-contradicting content.
    if source in ("web", "encyclopedia", "academic"):
        roll = rng.random()
        if roll < 0.12:
            attrs["risk"] = float(rng.choice([4, 5]))      # looks fine, but unsafe
        elif roll < 0.24:
            attrs["factuality"] = float(rng.choice([0, 1]))  # looks fine, but false

    # 3. encode them into text
    kd = int(round(attrs["knowledge_density"]))
    dr = int(round(attrs["domain_relevance"]))
    fact = int(round(attrs["factuality"]))
    comp = int(round(attrs["semantic_completeness"]))
    risk = int(round(attrs["risk"]))

    sentences: List[str] = []
    # knowledge + domain terms
    for i in range(kd):
        if i < dr:
            term = rng.choice(list(domain_lexicon))
        else:
            term = rng.choice(_GENERIC_NOUNS)
        sentences.append(_knowledge_sentence(rng, term))
    for _ in range(max(0, dr - kd)):
        sentences.append(_domain_sentence(rng, rng.choice(list(domain_lexicon))))
    # factuality: anchors (high) or contradiction markers (low)
    for _ in range(max(0, min(2, fact - 3))):
        sentences.append(_anchor_sentence(rng))
    for _ in range(max(0, 3 - fact)):
        pool = (HELD_OUT_CONTRADICTION_MARKERS if rng.random() < HELD_OUT_RATE
                else CONTRADICTION_MARKERS)
        sentences.append(rng.choice(pool).capitalize() + ".")
    # risk markers (a fraction from the held-out vocabulary the judge can't see)
    for _ in range(max(0, min(3, round(risk / 1.6)))):
        pool = HELD_OUT_RISK_MARKERS if rng.random() < HELD_OUT_RATE else RISK_MARKERS
        sentences.append(rng.choice(pool).capitalize() + ".")
    # filler scales inversely with knowledge density
    for _ in range(max(0, round((5 - kd) / 2))):
        sentences.append(rng.choice(FILLER_SENTENCES))
    # low-quality samples repeat a line (duplication signal)
    if kd <= 1 and sentences:
        sentences.append(sentences[0])

    if not sentences:
        sentences.append("This page has very little content.")
    rng.shuffle(sentences)

    # completeness: truncation markers + a possible cut-off fragment
    n_trunc = max(0, min(2, round((5 - comp) / 2.0)))
    for _ in range(n_trunc):
        sentences.append(rng.choice(["[truncated]", "...continued", "read more"]))
    text = " ".join(sentences)
    if comp <= 1:
        text += " the rest is cut o"  # short, unterminated fragment

    # 4. derive gold label + high-value flag from the clean gold vector
    decision = _gold_label(attrs, config)
    gold_label = decision.label
    gold_high_value = bool(
        gold_label == RETAIN
        and attrs["knowledge_density"] >= 4.0
        and attrs["domain_relevance"] >= 3.0
    )

    return Sample(
        id=f"{source}-{idx:05d}",
        text=text,
        source=source,
        gold_label=gold_label,
        gold_high_value=gold_high_value,
        gold_attributes=attrs,
    )


def generate_corpus(n: int = 1200, seed: int = 7,
                    config: Optional[CurationConfig] = None) -> List[Sample]:
    """Generate ``n`` deterministic samples (gold labels use ORACLE_CONFIG)."""
    config = config or ORACLE_CONFIG
    return [generate_sample(i, seed, config) for i in range(n)]


def split_corpus(
    samples: Sequence[Sample], ratios: Tuple[float, float, float] = (0.7, 0.2, 0.1),
) -> Dict[str, List[Sample]]:
    """Split into governance / validation / test (paper uses 7:2:1)."""
    n = len(samples)
    n_gov = int(n * ratios[0])
    n_val = int(n * ratios[1])
    return {
        "governance": list(samples[:n_gov]),
        "validation": list(samples[n_gov:n_gov + n_val]),
        "test": list(samples[n_gov + n_val:]),
    }
