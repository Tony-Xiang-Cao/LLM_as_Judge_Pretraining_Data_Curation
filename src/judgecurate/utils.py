"""Small shared helpers (pure stdlib).

Hoisted here so the pipeline's base-rate calibration and the baselines/operators
use *identical* definitions (the review found two divergent ``_quantile``
implementations — one rounding, one truncating).
"""

from __future__ import annotations

import hashlib
import math
from typing import List, Sequence


def quantile(sorted_vals: Sequence[float], q: float) -> float:
    """The ``q``-quantile of an already-sorted sequence (nearest-rank).

    One canonical definition used everywhere (pipeline + baselines + selection).
    """
    if not sorted_vals:
        return 0.0
    q = max(0.0, min(1.0, q))
    idx = int(round(q * (len(sorted_vals) - 1)))
    return sorted_vals[idx]


def hash_vector(text: str, dim: int = 512, ngram: int = 2) -> List[float]:
    """L2-normalised hashing vector over unigrams .. ``ngram``-grams.

    Used by the embedding baseline, the diversity selector, and semantic dedup
    so they share one text representation.
    """
    vec = [0.0] * dim
    toks = text.lower().split()
    grams = list(toks)
    for n in range(2, ngram + 1):
        grams += ["_".join(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    for g in grams:
        h = hashlib.blake2b(g.encode("utf-8"), digest_size=4)
        vec[int.from_bytes(h.digest(), "big") % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # inputs are L2-normalised
