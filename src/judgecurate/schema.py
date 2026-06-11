"""Core data structures for the judge-curate pipeline.

Everything here is pure-stdlib so the engine runs anywhere (including inside a
fresh container) with **zero third-party dependencies**.

The five knowledge attributes follow the taxonomy in ``docs/taxonomy.md``.
Four of them are *positive* (more is better) and one — ``risk`` — is a
*penalty* attribute (more is worse). All attributes live on an anchored
``0..5`` rubric, mirroring FineWeb-Edu's 0-5 educational score and the source
paper's discriminant ranges.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence

# --------------------------------------------------------------------------- #
# Attribute taxonomy
# --------------------------------------------------------------------------- #

#: All five knowledge attributes, in canonical order.
ATTRIBUTES: List[str] = [
    "knowledge_density",
    "domain_relevance",
    "factuality",
    "semantic_completeness",
    "risk",
]

#: The four positive attributes that contribute to the fusion score.
POSITIVE_ATTRIBUTES: List[str] = ATTRIBUTES[:4]

#: The single penalty attribute.
RISK_ATTRIBUTE: str = "risk"

#: Top of the anchored rubric scale (scores live in ``[0, SCALE_MAX]``).
SCALE_MAX: float = 5.0

# --------------------------------------------------------------------------- #
# Curation decision labels
# --------------------------------------------------------------------------- #

FILTER: int = 0   # drop the sample
REVIEW: int = 1   # boundary sample -> human review / down-weighted retention
RETAIN: int = 2   # keep the sample

LABEL_NAMES: Dict[int, str] = {FILTER: "filter", REVIEW: "review", RETAIN: "retain"}


def _clamp(x: float, lo: float = 0.0, hi: float = SCALE_MAX) -> float:
    return max(lo, min(hi, float(x)))


# --------------------------------------------------------------------------- #
# Judge output
# --------------------------------------------------------------------------- #

@dataclass
class JudgeScores:
    """A single structured judgement over the five attributes (0..5 each)."""

    knowledge_density: float = 0.0
    domain_relevance: float = 0.0
    factuality: float = 0.0
    semantic_completeness: float = 0.0
    risk: float = 0.0

    def __post_init__(self) -> None:
        for name in ATTRIBUTES:
            setattr(self, name, _clamp(getattr(self, name)))

    # -- conversions ------------------------------------------------------- #
    def to_vector(self) -> List[float]:
        return [getattr(self, name) for name in ATTRIBUTES]

    def to_dict(self) -> Dict[str, float]:
        return {name: getattr(self, name) for name in ATTRIBUTES}

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "JudgeScores":
        # Tolerant of extra keys and of a few common field aliases produced by
        # real LLM judges.
        aliases = {
            "knowledge": "knowledge_density",
            "density": "knowledge_density",
            "relevance": "domain_relevance",
            "domain": "domain_relevance",
            "factual_consistency": "factuality",
            "factual": "factuality",
            "completeness": "semantic_completeness",
            "semantic_integrity": "semantic_completeness",
            "risk_degree": "risk",
            "risk_level": "risk",
        }
        kw: Dict[str, float] = {}
        for k, v in d.items():
            key = k.strip().lower()
            key = aliases.get(key, key)
            if key in ATTRIBUTES and v is not None:
                kw[key] = float(v)
        return cls(**kw)

    @classmethod
    def from_vector(cls, vec: Sequence[float]) -> "JudgeScores":
        return cls(**dict(zip(ATTRIBUTES, vec)))


@dataclass
class JudgeOutput:
    """One round of judge output: scores plus optional provenance."""

    scores: JudgeScores
    rationale: str = ""
    raw: str = ""
    model: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "scores": self.scores.to_dict(),
            "rationale": self.rationale,
            "model": self.model,
        }


@dataclass
class CalibratedScores:
    """Aggregate of ``T`` judge rounds with a consistency coefficient.

    ``consistency`` is in ``[0, 1]``: 1.0 means perfectly stable across rounds,
    lower means the judge disagreed with itself and the fused score should be
    down-weighted (Section 2.3 of the paper).
    """

    scores: JudgeScores
    consistency: float = 1.0
    n_rounds: int = 1

    def to_dict(self) -> Dict[str, object]:
        return {
            "scores": self.scores.to_dict(),
            "consistency": self.consistency,
            "n_rounds": self.n_rounds,
        }


# --------------------------------------------------------------------------- #
# Curation configuration
# --------------------------------------------------------------------------- #

@dataclass
class CurationConfig:
    """All governance parameters (``Theta`` in the paper) in one place.

    Weights apply to the four *positive* attributes after normalising each to
    ``[0, 1]`` (dividing by :data:`SCALE_MAX`). ``lambda_risk`` scales the risk
    penalty. The three thresholds drive the keep/review/filter decision, and
    ``eta`` / ``target_error`` drive the feedback loop.
    """

    # Fusion weights for [knowledge_density, domain_relevance, factuality,
    # semantic_completeness]. Need not sum to 1 (they are renormalised).
    weights: Dict[str, float] = field(
        default_factory=lambda: {
            "knowledge_density": 0.20,
            "domain_relevance": 0.15,
            "factuality": 0.35,
            "semantic_completeness": 0.30,
        }
    )
    lambda_risk: float = 0.6      # risk penalty coefficient
    # A generic, deliberately lenient prior the pipeline starts from: tau_low is
    # set low, so the judge initially under-filters and lets borderline low-value
    # samples through. The feedback loop raises it toward the data's (unknown)
    # human-aligned target, which is what gives "+feedback" its lift.
    tau_low: float = 0.20         # below -> filter
    tau_high: float = 0.46        # above -> retain
    tau_risk: float = 0.60        # normalised risk >= this -> hard filter (safety gate)
    eta: float = 0.05             # feedback step size
    target_error: float = 0.10    # acceptable validation error
    n_rounds: int = 3             # judge rounds for consistency calibration
    # Confidence gate (selective prediction / Trust-or-Escalate): if the judge's
    # consistency falls below this, the sample is escalated to REVIEW instead of
    # being auto-decided. 0.0 disables the gate (default).
    min_consistency: float = 0.0
    scale_max: float = SCALE_MAX

    def normalized_weights(self) -> Dict[str, float]:
        total = sum(self.weights.get(a, 0.0) for a in POSITIVE_ATTRIBUTES) or 1.0
        return {a: self.weights.get(a, 0.0) / total for a in POSITIVE_ATTRIBUTES}

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "CurationConfig":
        known = {f for f in cls().__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


# --------------------------------------------------------------------------- #
# Decision + samples
# --------------------------------------------------------------------------- #

@dataclass
class Decision:
    """Outcome of curating a single sample."""

    label: int                       # FILTER / REVIEW / RETAIN
    fusion: float                    # multi-dimensional fusion score F_i
    score: float                     # comprehensive governance score S_i
    retention_weight: float          # u_i (priority weight for retained data)
    consistency: float = 1.0
    risk_norm: float = 0.0
    reason: str = ""

    @property
    def label_name(self) -> str:
        return LABEL_NAMES[self.label]

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["label_name"] = self.label_name
        return d


@dataclass
class Sample:
    """A corpus sample plus optional gold annotations for evaluation."""

    id: str
    text: str
    source: str = "unknown"
    gold_label: Optional[int] = None         # FILTER / REVIEW / RETAIN
    gold_high_value: Optional[bool] = None
    gold_attributes: Optional[Dict[str, float]] = None
    meta: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "Sample":
        known = {f for f in cls("", "").__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})
