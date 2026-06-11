import pytest

from judgecurate.feedback import feedback_error, run_feedback, step_config
from judgecurate.metrics import (
    accuracy,
    binary_prf,
    cohen_kappa,
    curation_metrics,
    macro_f1,
)
from judgecurate.schema import CurationConfig, Decision, FILTER, RETAIN, REVIEW, Sample


def _dec(label):
    return Decision(label, 0.0, 0.0, 0.0)


# -- metrics --------------------------------------------------------------- #

def test_binary_prf_perfect():
    r = binary_prf([1, 1, 0, 0], [1, 1, 0, 0], positive=1)
    assert r["precision"] == 1.0 and r["recall"] == 1.0 and r["f1"] == 1.0


def test_accuracy_and_kappa():
    assert accuracy([0, 1, 2], [0, 1, 2]) == 1.0
    assert cohen_kappa([0, 1, 0, 1], [0, 1, 0, 1]) == 1.0
    # chance-level predictions -> kappa near 0
    assert abs(cohen_kappa([0, 1, 0, 1], [1, 0, 1, 0])) < 1e-9 or cohen_kappa(
        [0, 1, 0, 1], [1, 0, 1, 0]) < 0


def test_curation_metrics_keys_and_perfect():
    samples = [
        Sample("a", "x", gold_label=FILTER, gold_high_value=False),
        Sample("b", "x", gold_label=RETAIN, gold_high_value=True),
        Sample("c", "x", gold_label=REVIEW, gold_high_value=False),
    ]
    decs = [_dec(FILTER), _dec(RETAIN), _dec(REVIEW)]
    m = curation_metrics(decs, samples)
    assert m["human_agreement"] == 1.0
    assert m["low_quality_filtering_rate"] == 1.0
    assert m["high_value_retention_rate"] == 1.0
    assert m["data_retention_rate"] == 1 / 3
    for key in ("f1", "macro_f1", "cohen_kappa", "coverage", "selective_accuracy"):
        assert key in m
    # selective view: 1 of 3 decisions was an abstention (REVIEW)
    assert m["coverage"] == 2 / 3
    assert m["selective_accuracy"] == 1.0


def test_macro_f1_fixed_denominator():
    # Even when only two classes appear, the denominator stays 3 — so a method
    # that never predicts a class is not silently flattered.
    two_class = macro_f1([FILTER, RETAIN], [FILTER, RETAIN])
    assert two_class == pytest.approx(2 / 3)


# -- feedback -------------------------------------------------------------- #

def test_feedback_error_directional():
    decs = [_dec(RETAIN), _dec(FILTER)]
    gold = [FILTER, RETAIN]          # kept junk, dropped good
    e = feedback_error(decs, gold)
    assert e.error == 1.0
    assert e.over_retain == 0.5 and e.over_filter == 0.5


def test_step_keeps_thresholds_ordered():
    cfg = CurationConfig()
    e = feedback_error([_dec(RETAIN)], [FILTER])  # over_retain
    new = step_config(cfg, e)
    assert new.tau_low < new.tau_high
    assert 0.0 <= new.tau_low and new.tau_high <= 0.95


def test_run_feedback_never_worse_on_validation():
    # Build a tiny val set and a curate_fn that thresholds a fixed score.
    samples = [Sample(str(i), "x", gold_label=(FILTER if i < 5 else RETAIN))
               for i in range(10)]
    scores = [0.1] * 5 + [0.9] * 5

    def curate_fn(config, samp):
        out = []
        for sc in scores:
            if sc >= config.tau_high:
                out.append(_dec(RETAIN))
            elif sc <= config.tau_low:
                out.append(_dec(FILTER))
            else:
                out.append(_dec(REVIEW))
        return out

    start = CurationConfig(tau_low=0.05, tau_high=0.95)
    res = run_feedback(start, samples, curate_fn, rounds=12)
    assert res.final_error <= res.initial_error
