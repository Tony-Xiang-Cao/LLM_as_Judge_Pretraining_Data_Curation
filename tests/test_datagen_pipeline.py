from judgecurate.baselines import ClassifierBaseline, EmbeddingBaseline, RuleBaseline
from judgecurate.datagen import generate_corpus, split_corpus
from judgecurate.pipeline import CurationPipeline
from judgecurate.schema import FILTER, RETAIN, REVIEW


def test_datagen_deterministic():
    a = generate_corpus(n=100, seed=3)
    b = generate_corpus(n=100, seed=3)
    assert [s.text for s in a] == [s.text for s in b]
    assert [s.gold_label for s in a] == [s.gold_label for s in b]


def test_datagen_labels_and_sources_valid():
    corpus = generate_corpus(n=300, seed=5)
    assert all(s.gold_label in (FILTER, REVIEW, RETAIN) for s in corpus)
    sources = {s.source for s in corpus}
    assert {"web", "encyclopedia", "academic", "noise"} & sources
    # all three classes should appear
    assert len({s.gold_label for s in corpus}) == 3


def test_split_sizes():
    corpus = generate_corpus(n=1000, seed=1)
    sp = split_corpus(corpus)
    assert len(sp["governance"]) == 700
    assert len(sp["validation"]) == 200
    assert len(sp["test"]) == 100


def test_pipeline_curate_returns_aligned_decisions():
    corpus = generate_corpus(n=60, seed=2)
    decs = CurationPipeline().curate(corpus)
    assert len(decs) == len(corpus)
    assert all(d.label in (FILTER, REVIEW, RETAIN) for d in decs)


def test_fit_feedback_improves_validation_error():
    sp = split_corpus(generate_corpus(n=900, seed=7))
    pipe = CurationPipeline()
    res = pipe.fit_feedback(sp["validation"], rounds=12)
    assert res.final_error <= res.initial_error
    assert pipe.config.tau_low <= pipe.config.tau_high


def test_baselines_fit_and_curate():
    sp = split_corpus(generate_corpus(n=400, seed=9))
    gov, test = sp["governance"], sp["test"]
    for B in (RuleBaseline, EmbeddingBaseline, ClassifierBaseline):
        decs = B().fit(gov).curate(test)
        assert len(decs) == len(test)
        assert all(d.label in (FILTER, REVIEW, RETAIN) for d in decs)
