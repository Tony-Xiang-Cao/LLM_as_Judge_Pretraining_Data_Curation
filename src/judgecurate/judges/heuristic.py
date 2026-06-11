"""HeuristicJudge — a deterministic, dependency-free LLM-as-Judge stand-in.

This backend implements the *exact same interface* as a real LLM judge but
scores the five attributes from transparent, inspectable text features. It
exists so the whole governance pipeline — fusion, risk gating, calibration,
feedback — is reproducible on a CPU with no API key and no GPU. Swap in
:class:`~judgecurate.judges.anthropic_judge.AnthropicJudge` to use a real model
with no other code changes.

The mapping from features to 0..5 scores mirrors the rubric in
``docs/taxonomy.md``. Per-round pseudo-noise (seeded by a stable hash, so it is
fully reproducible) gives the multi-round consistency calibration something to
average, emulating an LLM's sampling variance.
"""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Optional

from ..lexicons import (
    CONTRADICTION_MARKERS,
    DEFAULT_DOMAIN_LEXICON,
    FACT_ANCHORS,
    RISK_MARKERS,
    TRUNCATION_MARKERS,
)
from ..schema import JudgeOutput, JudgeScores
from .base import Judge

_NUMBER_RE = re.compile(r"\b\d[\d.,]*%?\b")
_YEAR_RE = re.compile(r"\b(?:1[5-9]\d\d|20\d\d)\b")
_SENT_SPLIT_RE = re.compile(r"[.!?]+")
_URL_RE = re.compile(r"https?://|www\.")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE_RE = re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b")
_WORD_RE = re.compile(r"[A-Za-z']+")


def _hash_unit(*parts: str) -> float:
    """Deterministic float in ``[0, 1)`` from arbitrary strings."""
    h = hashlib.blake2b("␟".join(parts).encode("utf-8"), digest_size=8)
    return int.from_bytes(h.digest(), "big") / 2 ** 64


def _count_any(text_lower: str, phrases: List[str]) -> int:
    return sum(text_lower.count(p) for p in phrases)


def extract_features(text: str, domain_lexicon: Optional[List[str]] = None,
                     risk_markers: Optional[List[str]] = None,
                     contradiction_markers: Optional[List[str]] = None,
                     ) -> Dict[str, float]:
    """Extract the transparent text features used to score attributes.

    The marker vocabularies are parameterisable so deployments can plug in
    their own blocklists (and so the benchmark can measure the gap between a
    lexicon-bound offline judge and one with a fuller vocabulary).
    """
    lexicon = domain_lexicon or DEFAULT_DOMAIN_LEXICON
    risk_lex = risk_markers or RISK_MARKERS
    contra_lex = contradiction_markers or CONTRADICTION_MARKERS
    low = text.lower()
    words = _WORD_RE.findall(low)
    n_words = len(words)

    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    # A sentence "completes" if the original text terminates it and it is not a
    # one-word fragment.
    terminators = len(re.findall(r"[.!?]", text))
    complete_sentences = sum(1 for s in sentences if len(s.split()) >= 4)
    frac_complete = (complete_sentences / len(sentences)) if sentences else 0.0
    # Reward proper terminal punctuation coverage.
    term_coverage = min(1.0, terminators / max(1, len(sentences)))

    domain_hits = sum(low.count(term) for term in lexicon)
    numbers = len(_NUMBER_RE.findall(text))
    years = len(_YEAR_RE.findall(text))
    fact_anchors = _count_any(low, FACT_ANCHORS)
    contradictions = _count_any(low, contra_lex)
    truncations = _count_any(low, TRUNCATION_MARKERS)
    risk_hits = _count_any(low, risk_lex)
    risk_patterns = (
        len(_URL_RE.findall(low)) + len(_EMAIL_RE.findall(low)) + len(_PHONE_RE.findall(low))
    )

    # Knowledge-bearing sentences: those carrying a number, year, anchor, or
    # domain term.
    kd_sentences = 0
    for s in sentences:
        sl = s.lower()
        if (_NUMBER_RE.search(s) or _YEAR_RE.search(s) or any(a in sl for a in FACT_ANCHORS)
                or any(t in sl for t in lexicon)):
            kd_sentences += 1

    ttr = (len(set(words)) / n_words) if n_words else 0.0

    return {
        "n_words": float(n_words),
        "n_sentences": float(len(sentences)),
        "frac_complete": frac_complete,
        "term_coverage": term_coverage,
        "domain_hits": float(domain_hits),
        "numbers": float(numbers),
        "years": float(years),
        "fact_anchors": float(fact_anchors),
        "contradictions": float(contradictions),
        "truncations": float(truncations),
        "risk_hits": float(risk_hits + risk_patterns),
        "kd_sentences": float(kd_sentences),
        "ttr": ttr,
    }


def _clamp5(x: float) -> float:
    return max(0.0, min(5.0, x))


class HeuristicJudge(Judge):
    """Feature-based offline judge. Deterministic given ``(text, round_idx)``."""

    name = "heuristic"

    def __init__(
        self,
        domain_lexicon: Optional[List[str]] = None,
        noise: float = 0.4,
        base_factuality: float = 3.0,
        risk_markers: Optional[List[str]] = None,
        contradiction_markers: Optional[List[str]] = None,
    ) -> None:
        self.domain_lexicon = domain_lexicon or DEFAULT_DOMAIN_LEXICON
        self.noise = noise
        self.base_factuality = base_factuality
        self.risk_markers = risk_markers
        self.contradiction_markers = contradiction_markers

    # -- attribute scoring ------------------------------------------------- #
    def _raw_scores(self, f: Dict[str, float]) -> Dict[str, float]:
        knowledge_density = _clamp5(f["kd_sentences"])
        domain_relevance = _clamp5(f["domain_hits"])
        factuality = _clamp5(
            self.base_factuality + min(2.0, f["fact_anchors"]) - 1.6 * f["contradictions"]
        )
        semantic_completeness = _clamp5(
            5.0 * (0.5 * f["frac_complete"] + 0.5 * f["term_coverage"]) - 2.0 * f["truncations"]
        )
        risk = _clamp5(1.6 * f["risk_hits"])
        return {
            "knowledge_density": knowledge_density,
            "domain_relevance": domain_relevance,
            "factuality": factuality,
            "semantic_completeness": semantic_completeness,
            "risk": risk,
        }

    def score_once(self, text: str, round_idx: int = 0) -> JudgeOutput:
        feats = extract_features(text, self.domain_lexicon,
                                 risk_markers=self.risk_markers,
                                 contradiction_markers=self.contradiction_markers)
        raw = self._raw_scores(feats)

        # Every round adds reproducible jitter, emulating the sampling variance
        # of a real LLM judge: a single call is noisy, and averaging several
        # rounds (consistency calibration) reduces that variance. Set
        # ``noise=0.0`` for a deterministic, noise-free reading (used in tests).
        if self.noise > 0:
            for attr in raw:
                jitter = (2.0 * _hash_unit(text, attr, str(round_idx)) - 1.0) * self.noise
                raw[attr] = _clamp5(raw[attr] + jitter)

        scores = JudgeScores.from_dict(raw)
        rationale = (
            f"kd_sents={feats['kd_sentences']:.0f} domain={feats['domain_hits']:.0f} "
            f"anchors={feats['fact_anchors']:.0f} contra={feats['contradictions']:.0f} "
            f"trunc={feats['truncations']:.0f} risk={feats['risk_hits']:.0f}"
        )
        return JudgeOutput(scores=scores, rationale=rationale, model=self.name)
