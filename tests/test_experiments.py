"""The harness reproduces the paper's qualitative findings.

Two layers:
  * a fast small run asserting the robust claims (with noise tolerance), and
  * a check that the committed canonical results (results/*.json, the numbers
    quoted in the README/paper) support the documented claims.

The documented claims (v0.2, on the de-circularized benchmark with held-out
marker vocabularies):
  C1. The zero-shot judge beats the supervised shallow classifier, which beats
      the rule filter.
  C2. Feedback calibration does not hurt, and helps at the canonical scale.
  C3. The full-vocabulary judge (LLM upper bound) clearly beats the
      lexicon-bound judge.
  C4. The distilled student trained on the judge's *own* labels is competitive
      with the classifier trained on gold labels (the FineWeb-Edu recipe).
  C5. Risk control is the single most important module in the ablation.
"""

import json
import os

import pytest

from judgecurate.experiments import run_ablation, run_method_comparison

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = 0.03  # small-sample noise tolerance


def _mf(result, name):
    return result["methods"][name]["macro_f1"]["mean"]


def test_harness_robust_claims():
    res = run_method_comparison(seeds=[7, 11, 23], n=800)
    rule = _mf(res, "Rule-based")
    clf = _mf(res, "Classifier-based")
    distilled = _mf(res, "Distilled-judge")
    judge = _mf(res, "LLM-as-Judge w/o Feedback")
    proposed = _mf(res, "Proposed (Judge+Feedback)")
    upper = _mf(res, "Proposed (full-vocabulary judge)")

    assert judge > clf > rule                  # C1
    assert proposed >= judge - TOL             # C2 (no harm within noise)
    assert upper > proposed                    # C3
    assert distilled >= clf - TOL              # C4 (judge labels ~ gold labels)
    assert res["feedback_strategy_per_seed"]   # attribution is recorded


def test_ablation_risk_dominates():
    res = run_ablation(seeds=[7, 11, 23], n=800)
    abl = res["ablation"]
    full = abl["Full Model"]["macro_f1"]["mean"]
    for name in res["ablation_order"]:
        assert full >= abl[name]["macro_f1"]["mean"] - TOL
    assert abl["w/o Risk"]["macro_f1"]["mean"] < full - 0.03   # C5


def _load(name):
    path = os.path.join(ROOT, "results", name)
    if not os.path.exists(path):
        pytest.skip(f"{name} not generated; run scripts/run_experiments.py")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def test_committed_method_comparison_claims():
    res = _load("method_comparison.json")
    mf = {m: res["methods"][m]["macro_f1"]["mean"] for m in res["method_order"]}

    assert mf["Rule-based"] < mf["Embedding-based"] < mf["Classifier-based"]   # C1
    assert mf["Classifier-based"] < mf["LLM-as-Judge w/o Feedback"]            # C1
    assert mf["Proposed (Judge+Feedback)"] > mf["LLM-as-Judge w/o Feedback"]   # C2 strict
    assert (mf["Proposed (full-vocabulary judge)"]
            > mf["Proposed (Judge+Feedback)"] + 0.03)                          # C3 clear
    assert mf["Distilled-judge"] >= mf["Classifier-based"] - 0.01              # C4
    # honest attribution recorded for every seed
    assert len(res["feedback_strategy_per_seed"]) == len(res["config"]["seeds"])


def test_committed_ablation_full_best():
    res = _load("ablation.json")
    abl = res["ablation"]
    full = abl["Full Model"]["macro_f1"]["mean"]
    for name in res["ablation_order"]:
        if name != "Full Model":
            assert full > abl[name]["macro_f1"]["mean"]
    # risk is the dominant module
    drops = {n: full - abl[n]["macro_f1"]["mean"]
             for n in res["ablation_order"] if n != "Full Model"}
    assert max(drops, key=drops.get) == "w/o Risk"
