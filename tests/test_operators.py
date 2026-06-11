"""Corpus operators: dedup, diversity selection, decontamination, panel judge."""

from judgecurate.datagen import generate_corpus
from judgecurate.judges import HeuristicJudge
from judgecurate.judges.panel import PanelJudge
from judgecurate.metrics import krippendorff_alpha_ordinal
from judgecurate.operators import (
    Decontaminator,
    MinHashDeduplicator,
    diversity_metrics,
    diversity_select,
    semantic_dedup,
)
from judgecurate.pipeline import CurationPipeline
from judgecurate.schema import Sample


def _corpus_with_dups(n=120, n_dups=8):
    corpus = generate_corpus(n=n, seed=3)
    dups = [Sample(id=f"dup-{i}", text=corpus[i].text, source="web",
                   gold_label=corpus[i].gold_label) for i in range(n_dups)]
    return corpus + dups, n_dups


# -- MinHash dedup ---------------------------------------------------------- #

def test_minhash_drops_exact_duplicates():
    samples, n_dups = _corpus_with_dups()
    kept, dropped = MinHashDeduplicator(threshold=0.8).deduplicate(samples)
    assert len(dropped) >= n_dups          # at least the injected exact copies
    assert len(kept) + len(dropped) == len(samples)
    # injected exact copies must not survive
    assert not any(s.id.startswith("dup-") for s in kept)


def test_minhash_keeps_distinct_documents():
    a = Sample("a", "the photon energy was measured at 42 units in 1923", "web")
    b = Sample("b", "completely unrelated cooking recipe with garlic and onions", "web")
    kept, dropped = MinHashDeduplicator().deduplicate([a, b])
    assert len(kept) == 2 and not dropped


def test_minhash_validates_band_config():
    import pytest
    with pytest.raises(ValueError):
        MinHashDeduplicator(num_perm=64, bands=7)


# -- Semantic dedup --------------------------------------------------------- #

def test_semantic_dedup_drops_copies():
    samples, n_dups = _corpus_with_dups()
    kept, dropped = semantic_dedup(samples, epsilon=0.95)
    assert len(dropped) >= n_dups
    assert len(kept) + len(dropped) == len(samples)


# -- Diversity selection ---------------------------------------------------- #

def test_diversity_select_frontier():
    corpus = generate_corpus(n=300, seed=5)
    decs = CurationPipeline().curate(corpus)
    scores = [d.score for d in decs]

    topk = diversity_select(corpus, scores, budget=80, temperature=0.0)
    mixed = diversity_select(corpus, scores, budget=80, temperature=0.7)
    assert len(topk) == len(mixed) == 80

    q = lambda idx: sum(scores[i] for i in idx) / len(idx)  # noqa: E731
    d = lambda idx: diversity_metrics([corpus[i] for i in idx])[  # noqa: E731
        "mean_pairwise_distance"]
    # temperature trades quality for coverage
    assert q(topk) >= q(mixed)
    assert d(mixed) >= d(topk)


def test_diversity_select_edges():
    corpus = generate_corpus(n=10, seed=1)
    scores = list(range(10))
    assert diversity_select(corpus, scores, budget=0) == []
    assert len(diversity_select(corpus, scores, budget=99)) == 10
    # temperature=0 is exact top-k
    assert diversity_select(corpus, scores, budget=3, temperature=0.0) == [7, 8, 9]


# -- Decontamination -------------------------------------------------------- #

def test_decontaminator_flags_overlap():
    bench = ["alpha beta gamma delta epsilon zeta eta theta iota kappa"]
    deco = Decontaminator(bench, n=5)
    dirty = Sample("d", "noise alpha beta gamma delta epsilon more text", "web")
    clean = Sample("c", "totally different words about enzymes and catalysts", "web")
    kept, flagged = deco.split([clean, dirty])
    assert [s.id for s in kept] == ["c"]
    assert [s.id for s in flagged] == ["d"]


# -- Panel judge + agreement ------------------------------------------------ #

def test_panel_judge_aggregates_members():
    panel = PanelJudge([
        HeuristicJudge(noise=0.2),
        HeuristicJudge(noise=0.5, base_factuality=2.5),
    ])
    cal = panel.judge("The enzyme was measured at 5 units in 1999.", n_rounds=2)
    assert cal.n_rounds == 4               # 2 members x 2 rounds each
    assert 0.0 <= cal.consistency <= 1.0


def test_krippendorff_alpha_bounds():
    assert krippendorff_alpha_ordinal([[3, 3], [1, 1]]) == 1.0
    noisy = krippendorff_alpha_ordinal([[3, 4], [1, 0], [5, 4]])
    assert 0.0 < noisy < 1.0
    assert krippendorff_alpha_ordinal([]) == 1.0   # vacuous
