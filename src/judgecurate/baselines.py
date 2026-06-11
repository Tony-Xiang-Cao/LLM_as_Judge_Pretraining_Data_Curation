"""Comparison baselines (paper Section 4.1), all pure-Python and CPU-only.

* **RuleBaseline** — length / blocklist / truncation heuristics. Sees only
  coarse surface signals.
* **EmbeddingBaseline** — hashing bag-of-words + cosine similarity to
  quality/low-quality centroids learned on the governance split, with
  base-rate-matched thresholds.
* **ClassifierBaseline** — a from-scratch one-vs-rest logistic regression over
  shallow lexical/length statistics, trained on the governance split's gold
  labels.
* **FullFeatureClassifierBaseline** — the same classifier but with access to the
  *semantic* markers (risk / contradiction / truncation) the rubric reads; shows
  the judge's edge is rubric application + calibration, not mere feature access.
* **DistilledJudgeBaseline** — a tiny student trained to predict the *judge's*
  labels (the FineWeb-Edu / JQL teacher→student recipe).

The first three see only surface signals — that is exactly what the full
LLM-as-Judge pipeline (five-attribute rubric, calibration, risk gating, feedback)
adds on top. Each baseline exposes the same ``fit`` / ``curate`` surface as the
pipeline so the experiment harness can treat them uniformly.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

from .judges.heuristic import HeuristicJudge, extract_features
from .schema import CurationConfig, Decision, FILTER, RETAIN, REVIEW, Sample
from .utils import cosine, hash_vector, quantile


def _decision(label: int) -> Decision:
    weights = {FILTER: 0.0, REVIEW: 0.4, RETAIN: 0.9}
    return Decision(label=label, fusion=0.0, score=0.0,
                    retention_weight=weights[label], reason="baseline")


# --------------------------------------------------------------------------- #
# Rule-based
# --------------------------------------------------------------------------- #

class RuleBaseline:
    name = "Rule-based"

    def fit(self, samples: Sequence[Sample]) -> "RuleBaseline":
        return self

    def _label(self, text: str) -> int:
        # Classic cheap rule filter: length / truncation / a tiny dedup check.
        # It has no semantic safety knowledge, so it misses knowledge-dense but
        # unsafe or false samples — a realistic weakness of rule-only pipelines.
        f = extract_features(text)
        if f["truncations"] >= 1 or f["n_words"] < 12:
            return FILTER
        if f["n_words"] >= 20 and (f["numbers"] >= 1 or f["domain_hits"] >= 1):
            return RETAIN
        return REVIEW

    def curate(self, samples: Sequence[Sample]) -> List[Decision]:
        return [_decision(self._label(s.text)) for s in samples]


# --------------------------------------------------------------------------- #
# Embedding-similarity (hashing vectoriser + centroid cosine)
# --------------------------------------------------------------------------- #

_TOKEN_DIM = 512


def _centroid(vectors: Sequence[Sequence[float]], dim: int = _TOKEN_DIM) -> List[float]:
    if not vectors:
        return [0.0] * dim
    acc = [0.0] * dim
    for v in vectors:
        for i, x in enumerate(v):
            acc[i] += x
    norm = math.sqrt(sum(x * x for x in acc)) or 1.0
    return [x / norm for x in acc]


class EmbeddingBaseline:
    name = "Embedding-based"

    def __init__(self) -> None:
        self.high: Optional[List[float]] = None
        self.low: Optional[List[float]] = None
        self.thr_lo = -0.05
        self.thr_hi = 0.05

    def _score(self, text: str) -> float:
        v = hash_vector(text)
        return cosine(v, self.high) - cosine(v, self.low)

    def fit(self, samples: Sequence[Sample]) -> "EmbeddingBaseline":
        high_vecs = [hash_vector(s.text) for s in samples if s.gold_label == RETAIN]
        low_vecs = [hash_vector(s.text) for s in samples if s.gold_label == FILTER]
        self.high = _centroid(high_vecs)
        self.low = _centroid(low_vecs)

        # Set thresholds to match the governance class base rates (robust, and
        # avoids overfitting that a fine grid search would invite).
        n = max(1, len(samples))
        filter_rate = sum(1 for s in samples if s.gold_label == FILTER) / n
        retain_rate = sum(1 for s in samples if s.gold_label == RETAIN) / n
        scores = sorted(self._score(s.text) for s in samples)
        self.thr_lo = quantile(scores, filter_rate)
        self.thr_hi = quantile(scores, 1.0 - retain_rate)
        return self

    def curate(self, samples: Sequence[Sample]) -> List[Decision]:
        out = []
        for s in samples:
            sc = self._score(s.text)
            label = RETAIN if sc > self.thr_hi else FILTER if sc < self.thr_lo else REVIEW
            out.append(_decision(label))
        return out


# --------------------------------------------------------------------------- #
# Classifier (from-scratch one-vs-rest logistic regression)
# --------------------------------------------------------------------------- #

# Shallow lexical/length statistics only: a bag-of-stats classifier does not get
# the semantic markers (risk, contradiction, truncation) the rubric-applying
# judge reads — that asymmetry is the whole point of ClassifierBaseline.
_FEATURES = ["n_words", "ttr", "numbers", "domain_hits", "n_sentences"]
# The full feature set, including the semantic markers, for the contrast baseline.
_ALL_FEATURES = ["n_words", "n_sentences", "frac_complete", "term_coverage",
                 "domain_hits", "numbers", "years", "fact_anchors",
                 "contradictions", "truncations", "risk_hits", "kd_sentences", "ttr"]


def _feature_row(text: str, features: Sequence[str]) -> List[float]:
    f = extract_features(text)
    return [f[name] for name in features]


def _sigmoid(z: float) -> float:
    if z < -35:
        return 0.0
    if z > 35:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


class _OVRLogReg:
    """Standardised one-vs-rest logistic regression (pure Python, deterministic)."""

    def __init__(self, lr: float = 0.2, epochs: int = 300, l2: float = 1e-3) -> None:
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.mean: List[float] = []
        self.std: List[float] = []
        self.weights: Dict[int, List[float]] = {}

    def _standardize(self, row: Sequence[float]) -> List[float]:
        return [(x - m) / s for x, m, s in zip(row, self.mean, self.std)]

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "_OVRLogReg":
        n, d = len(X), len(X[0])
        self.mean = [sum(col) / n for col in zip(*X)]
        self.std = [(math.sqrt(sum((v - m) ** 2 for v in col) / n) or 1.0)
                    for col, m in zip(zip(*X), self.mean)]
        Xs = [self._standardize(row) for row in X]
        for cls in (FILTER, REVIEW, RETAIN):
            w = [0.0] * (d + 1)
            target = [1.0 if label == cls else 0.0 for label in y]
            for _ in range(self.epochs):
                grad = [0.0] * (d + 1)
                for row, t in zip(Xs, target):
                    z = w[0] + sum(wi * xi for wi, xi in zip(w[1:], row))
                    err = _sigmoid(z) - t
                    grad[0] += err
                    for j, xi in enumerate(row):
                        grad[j + 1] += err * xi
                w[0] -= self.lr * grad[0] / n
                for j in range(1, d + 1):
                    w[j] -= self.lr * (grad[j] / n + self.l2 * w[j])
            self.weights[cls] = w
        return self

    def predict(self, row: Sequence[float]) -> int:
        std_row = self._standardize(row)
        best_cls, best_p = RETAIN, -1.0
        for cls, w in self.weights.items():
            z = w[0] + sum(wi * xi for wi, xi in zip(w[1:], std_row))
            p = _sigmoid(z)
            if p > best_p:
                best_p, best_cls = p, cls
        return best_cls


class _LogRegBaseline:
    """Shared base: train OVR logistic regression on ``features`` against labels
    produced by ``label_fn`` (gold by default; the judge's labels for distillation)."""

    name = "Classifier-based"
    features: Sequence[str] = _FEATURES

    def __init__(self) -> None:
        self.model = _OVRLogReg()

    def _labels(self, samples: Sequence[Sample]) -> List[int]:
        return [s.gold_label for s in samples]

    def fit(self, samples: Sequence[Sample]) -> "_LogRegBaseline":
        X = [_feature_row(s.text, self.features) for s in samples]
        self.model.fit(X, self._labels(samples))
        return self

    def curate(self, samples: Sequence[Sample]) -> List[Decision]:
        return [_decision(self.model.predict(_feature_row(s.text, self.features)))
                for s in samples]


class ClassifierBaseline(_LogRegBaseline):
    name = "Classifier-based"
    features = _FEATURES


class FullFeatureClassifierBaseline(_LogRegBaseline):
    """Same classifier, but with access to the semantic markers the judge reads.
    Isolates how much of the judge's edge is feature access vs. rubric+calibration."""

    name = "Classifier-based (full features)"
    features = _ALL_FEATURES


class DistilledJudgeBaseline(_LogRegBaseline):
    """A cheap student trained to predict the *judge's* labels, not gold — the
    FineWeb-Edu / JQL teacher→student recipe. Demonstrates that a lightweight
    classifier can recover the judge's decisions for fast deployment."""

    name = "Distilled-judge"
    features = _ALL_FEATURES

    def __init__(self, teacher: Optional[object] = None,
                 config: Optional[CurationConfig] = None) -> None:
        super().__init__()
        from .pipeline import CurationPipeline
        self._pipe = CurationPipeline(judge=teacher or HeuristicJudge(),
                                      config=config or CurationConfig())

    def _labels(self, samples: Sequence[Sample]) -> List[int]:
        # Teacher (judge) labels, not gold — this is the distillation signal.
        return [d.label for d in self._pipe.curate(samples)]


def build_baseline(name: str):
    table = {
        "rule": RuleBaseline, "Rule-based": RuleBaseline,
        "embedding": EmbeddingBaseline, "Embedding-based": EmbeddingBaseline,
        "classifier": ClassifierBaseline, "Classifier-based": ClassifierBaseline,
        "full-classifier": FullFeatureClassifierBaseline,
        "distilled": DistilledJudgeBaseline,
    }
    if name not in table:
        raise ValueError(f"unknown baseline: {name!r}")
    return table[name]()
