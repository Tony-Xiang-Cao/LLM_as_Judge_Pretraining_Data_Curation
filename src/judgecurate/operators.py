"""Corpus-level curation operators (pure stdlib, CPU-only).

Per-document scoring is not enough: modern pipelines (FineWeb, DCLM,
Nemotron-CC, Ultra-FineWeb) treat **deduplication**, **diversity-aware
selection**, and **benchmark decontamination** as first-class stages. These
operators implement CPU-feasible versions of each:

* :class:`MinHashDeduplicator` — near-duplicate removal via MinHash + LSH
  banding over token shingles (Lee et al. 2022; Penedo et al. 2024).
* :func:`semantic_dedup` — SemDeDup-style (Abbas et al. 2023): cluster hashing
  vectors and drop near-cosine-duplicates within each cluster.
* :func:`diversity_select` — quality–diversity selection with a temperature
  knob interpolating between top-k-by-score and cluster-balanced coverage
  (QuRating's key finding that pure top-k collapses diversity; Wettig et al.
  2024; D4, Tirumala et al. 2023).
* :func:`decontaminate` — n-gram overlap check against held-out benchmarks
  (the 13-gram standard from GPT-3/Gopher).

All deterministic; no third-party dependencies.
"""

from __future__ import annotations

import hashlib
import random
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from .schema import Sample
from .utils import cosine, hash_vector

# --------------------------------------------------------------------------- #
# MinHash near-duplicate detection
# --------------------------------------------------------------------------- #


def _shingles(text: str, k: int = 3) -> Set[str]:
    toks = text.lower().split()
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def _minhash_signature(shingles: Set[str], num_perm: int = 64) -> List[int]:
    """One blake2b hash per shingle, salted per permutation; min per permutation."""
    if not shingles:
        return [0] * num_perm
    sig = []
    for p in range(num_perm):
        salt = p.to_bytes(2, "big")
        sig.append(min(
            int.from_bytes(hashlib.blake2b(salt + s.encode("utf-8"),
                                           digest_size=8).digest(), "big")
            for s in shingles
        ))
    return sig


class MinHashDeduplicator:
    """Near-duplicate detection with MinHash signatures + LSH banding.

    Documents whose estimated Jaccard similarity exceeds ``threshold`` are
    treated as duplicates; the first-seen document in each duplicate set is
    kept. ``num_perm`` permutations are split into ``bands`` bands — a pair is
    a *candidate* if any band matches, then candidates are verified against
    the threshold using the full signatures.
    """

    def __init__(self, threshold: float = 0.8, num_perm: int = 64,
                 bands: int = 16, shingle_k: int = 3) -> None:
        if num_perm % bands:
            raise ValueError("num_perm must be divisible by bands")
        self.threshold = threshold
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.shingle_k = shingle_k

    def _signature(self, text: str) -> List[int]:
        return _minhash_signature(_shingles(text, self.shingle_k), self.num_perm)

    @staticmethod
    def _estimate_jaccard(a: Sequence[int], b: Sequence[int]) -> float:
        return sum(1 for x, y in zip(a, b) if x == y) / len(a)

    def deduplicate(self, samples: Sequence[Sample]) -> Tuple[List[Sample], List[Sample]]:
        """Return ``(kept, dropped)`` preserving input order (first-seen wins)."""
        buckets: Dict[Tuple[int, int], List[int]] = {}
        signatures: List[List[int]] = []
        kept_idx: List[int] = []
        dropped_idx: List[int] = []

        for i, s in enumerate(samples):
            sig = self._signature(s.text)
            signatures.append(sig)
            # candidate kept-docs sharing any LSH band
            candidates: Set[int] = set()
            keys = []
            for b in range(self.bands):
                band = tuple(sig[b * self.rows:(b + 1) * self.rows])
                key = (b, hash(band))
                keys.append(key)
                candidates.update(buckets.get(key, ()))
            is_dup = any(
                self._estimate_jaccard(sig, signatures[j]) >= self.threshold
                for j in candidates
            )
            if is_dup:
                dropped_idx.append(i)
                continue
            kept_idx.append(i)
            for key in keys:
                buckets.setdefault(key, []).append(i)

        return [samples[i] for i in kept_idx], [samples[i] for i in dropped_idx]


# --------------------------------------------------------------------------- #
# SemDeDup-style semantic dedup
# --------------------------------------------------------------------------- #


def _kmeans(vectors: List[List[float]], k: int, iters: int = 8,
            seed: int = 0) -> List[int]:
    """Tiny deterministic k-means over L2-normalised vectors (cosine ≈ dot)."""
    n = len(vectors)
    if n == 0:
        return []
    k = max(1, min(k, n))
    rng = random.Random(seed)
    centroids = [list(vectors[i]) for i in rng.sample(range(n), k)]
    assign = [0] * n
    for _ in range(iters):
        for i, v in enumerate(vectors):
            assign[i] = max(range(k), key=lambda c: cosine(v, centroids[c]))
        for c in range(k):
            members = [vectors[i] for i in range(n) if assign[i] == c]
            if not members:
                continue
            acc = [sum(col) for col in zip(*members)]
            norm = sum(x * x for x in acc) ** 0.5 or 1.0
            centroids[c] = [x / norm for x in acc]
    return assign


def semantic_dedup(samples: Sequence[Sample], epsilon: float = 0.92,
                   n_clusters: int = 0, seed: int = 0,
                   ) -> Tuple[List[Sample], List[Sample]]:
    """Drop documents within cosine ``epsilon`` of an earlier kept document.

    SemDeDup (Abbas et al. 2023): embed, cluster, and prune near-duplicates
    *within* clusters so the comparison stays near-linear. Returns
    ``(kept, dropped)`` in input order.
    """
    vectors = [hash_vector(s.text) for s in samples]
    k = n_clusters or max(1, int(len(samples) ** 0.5))
    assign = _kmeans(vectors, k, seed=seed)

    kept_idx: List[int] = []
    dropped_idx: List[int] = []
    kept_by_cluster: Dict[int, List[int]] = {}
    for i in range(len(samples)):
        cluster = assign[i]
        if any(cosine(vectors[i], vectors[j]) >= epsilon
               for j in kept_by_cluster.get(cluster, ())):
            dropped_idx.append(i)
        else:
            kept_idx.append(i)
            kept_by_cluster.setdefault(cluster, []).append(i)
    return [samples[i] for i in kept_idx], [samples[i] for i in dropped_idx]


# --------------------------------------------------------------------------- #
# Quality–diversity selection
# --------------------------------------------------------------------------- #


def diversity_select(samples: Sequence[Sample], scores: Sequence[float],
                     budget: int, temperature: float = 0.5,
                     n_clusters: int = 0, seed: int = 0) -> List[int]:
    """Select ``budget`` indices balancing quality and semantic coverage.

    ``temperature = 0`` → pure top-k by score (max quality, least coverage);
    ``temperature = 1`` → cluster-balanced round-robin (max coverage). In
    between, a fraction ``(1 - temperature)`` of the budget is filled top-k and
    the remainder is filled round-robin across semantic clusters by quality
    rank — implementing QuRating's quality↔diversity trade-off knob.

    Returns the selected indices (deterministic).
    """
    n = len(samples)
    budget = max(0, min(budget, n))
    if budget == 0:
        return []
    by_quality = sorted(range(n), key=lambda i: (-scores[i], i))
    if temperature <= 0:
        return sorted(by_quality[:budget])

    vectors = [hash_vector(s.text) for s in samples]
    k = n_clusters or max(1, int(n ** 0.5))
    assign = _kmeans(vectors, k, seed=seed)

    n_topk = int(round(budget * (1.0 - temperature)))
    selected = set(by_quality[:n_topk])

    # Round-robin the remaining budget across clusters, best-first per cluster.
    queues: Dict[int, List[int]] = {}
    for i in by_quality:
        if i not in selected:
            queues.setdefault(assign[i], []).append(i)
    order = sorted(queues.keys())
    while len(selected) < budget and order:
        progressed = False
        for c in list(order):
            if queues[c]:
                selected.add(queues[c].pop(0))
                progressed = True
                if len(selected) >= budget:
                    break
        order = [c for c in order if queues[c]]
        if not progressed:
            break
    return sorted(selected)


def diversity_metrics(samples: Sequence[Sample]) -> Dict[str, float]:
    """Coverage diagnostics for a (retained) set: mean pairwise cosine distance
    over hashing vectors (higher = more diverse) and distinct-unigram ratio."""
    n = len(samples)
    if n < 2:
        return {"mean_pairwise_distance": 0.0, "distinct_unigram_ratio": 1.0 if n else 0.0}
    vectors = [hash_vector(s.text) for s in samples]
    # Cap the pair count so this stays cheap on big sets (deterministic stride).
    pairs = 0
    acc = 0.0
    stride = max(1, (n * (n - 1) // 2) // 2000)
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            if idx % stride == 0:
                acc += 1.0 - cosine(vectors[i], vectors[j])
                pairs += 1
            idx += 1
    tokens: List[str] = []
    for s in samples:
        tokens.extend(s.text.lower().split())
    return {
        "mean_pairwise_distance": acc / max(1, pairs),
        "distinct_unigram_ratio": len(set(tokens)) / max(1, len(tokens)),
    }


# --------------------------------------------------------------------------- #
# Benchmark decontamination
# --------------------------------------------------------------------------- #


def _ngram_hashes(text: str, n: int) -> Set[int]:
    toks = text.lower().split()
    out: Set[int] = set()
    for i in range(len(toks) - n + 1):
        g = " ".join(toks[i:i + n])
        out.add(int.from_bytes(hashlib.blake2b(g.encode("utf-8"),
                                               digest_size=8).digest(), "big"))
    return out


class Decontaminator:
    """Flag documents sharing n-grams with held-out benchmark text.

    The 13-gram overlap criterion is the de-facto standard (GPT-3, Gopher,
    FineWeb). ``n`` defaults to 13; lower it for short benchmark documents.
    """

    def __init__(self, benchmark_texts: Iterable[str], n: int = 13) -> None:
        self.n = n
        self.index: Set[int] = set()
        for t in benchmark_texts:
            self.index |= _ngram_hashes(t, n)

    def is_contaminated(self, text: str) -> bool:
        return not self.index.isdisjoint(_ngram_hashes(text, self.n))

    def split(self, samples: Sequence[Sample]) -> Tuple[List[Sample], List[Sample]]:
        """Return ``(clean, contaminated)`` in input order."""
        clean, contaminated = [], []
        for s in samples:
            (contaminated if self.is_contaminated(s.text) else clean).append(s)
        return clean, contaminated
