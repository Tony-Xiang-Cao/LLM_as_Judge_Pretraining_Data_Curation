"""Reproducible experiment harness: method comparison + ablation.

Mirrors the paper's Section 4. Both experiments average over several seeds
(the paper averages 3 runs) because a single small split is noisy;
the *mean* ordering is stable and is what we report.

Everything is pure-Python / CPU and deterministic given the seeds.
"""

from __future__ import annotations

from statistics import mean, pstdev
from typing import Callable, Dict, List, Sequence

from .baselines import (
    ClassifierBaseline,
    DistilledJudgeBaseline,
    EmbeddingBaseline,
    FullFeatureClassifierBaseline,
    RuleBaseline,
)
from .datagen import (
    HELD_OUT_CONTRADICTION_MARKERS,
    HELD_OUT_RISK_MARKERS,
    generate_corpus,
    split_corpus,
)
from .judges.heuristic import HeuristicJudge
from .lexicons import CONTRADICTION_MARKERS, RISK_MARKERS
from .metrics import curation_metrics
from .pipeline import CurationPipeline
from .schema import CurationConfig


def full_vocabulary_judge() -> HeuristicJudge:
    """An offline judge whose marker vocabulary includes the benchmark's
    held-out paraphrases — an upper bound simulating an LLM judge that
    actually understands paraphrased risk/contradiction signals instead of
    matching a fixed lexicon."""
    return HeuristicJudge(
        risk_markers=RISK_MARKERS + HELD_OUT_RISK_MARKERS,
        contradiction_markers=CONTRADICTION_MARKERS + HELD_OUT_CONTRADICTION_MARKERS,
    )

DEFAULT_SEEDS = [7, 11, 23, 42, 101]
DEFAULT_N = 3000
FEEDBACK_ROUNDS = 16

METHOD_ORDER = [
    "Rule-based",
    "Embedding-based",
    "Classifier-based",
    "Classifier-based (full features)",
    "Distilled-judge",
    "LLM-as-Judge w/o Feedback",
    "Proposed (Judge+Feedback)",
    "Proposed (full-vocabulary judge)",
]
METRIC_KEYS = [
    "data_retention_rate",
    "low_quality_filtering_rate",
    "high_value_retention_rate",
    "human_agreement",
    "macro_f1",
    "f1",
]
ABLATION_ORDER = ["w/o Calibration", "w/o Risk", "w/o Weight", "w/o Feedback", "Full Model"]


def _aggregate(per_seed: Dict[str, Dict[str, List[float]]]) -> Dict[str, Dict[str, dict]]:
    out: Dict[str, Dict[str, dict]] = {}
    for name, metrics in per_seed.items():
        out[name] = {
            k: {"mean": mean(v), "std": pstdev(v) if len(v) > 1 else 0.0}
            for k, v in metrics.items()
        }
    return out


def run_method_comparison(
    seeds: Sequence[int] = DEFAULT_SEEDS, n: int = DEFAULT_N,
) -> Dict[str, object]:
    """Reproduce Table 3 (mean ± std over seeds)."""
    per_seed: Dict[str, Dict[str, List[float]]] = {
        m: {k: [] for k in METRIC_KEYS} for m in METHOD_ORDER
    }
    feedback_strategies: List[str] = []
    for seed in seeds:
        sp = split_corpus(generate_corpus(n=n, seed=seed))
        gov, val, test = sp["governance"], sp["validation"], sp["test"]

        results = {}
        for Baseline in (RuleBaseline, EmbeddingBaseline, ClassifierBaseline,
                         FullFeatureClassifierBaseline, DistilledJudgeBaseline):
            b = Baseline().fit(gov)
            results[b.name] = curation_metrics(b.curate(test), test)

        results["LLM-as-Judge w/o Feedback"] = curation_metrics(
            CurationPipeline().curate(test), test
        )
        pipe = CurationPipeline()
        fb = pipe.fit_feedback(val, rounds=FEEDBACK_ROUNDS)
        feedback_strategies.append(fb.strategy)
        results["Proposed (Judge+Feedback)"] = curation_metrics(pipe.curate(test), test)

        # Upper bound: the same pipeline with a judge that understands the
        # held-out paraphrase vocabulary (what a real LLM judge would see).
        ub = CurationPipeline(judge=full_vocabulary_judge())
        ub.fit_feedback(val, rounds=FEEDBACK_ROUNDS)
        results["Proposed (full-vocabulary judge)"] = curation_metrics(ub.curate(test), test)

        for m in METHOD_ORDER:
            for k in METRIC_KEYS:
                per_seed[m][k].append(results[m][k])

    return {
        "config": {"seeds": list(seeds), "n": n, "feedback_rounds": FEEDBACK_ROUNDS},
        "methods": _aggregate(per_seed),
        "method_order": METHOD_ORDER,
        # Honest attribution: which calibration strategy ("iterative" eta-step
        # vs "base_rate" matching) the feedback loop adopted, per seed.
        "feedback_strategy_per_seed": feedback_strategies,
    }


def _variant_configs() -> Dict[str, Callable[[], CurationConfig]]:
    pos = ["knowledge_density", "domain_relevance", "factuality", "semantic_completeness"]
    return {
        "w/o Calibration": lambda: CurationConfig(n_rounds=1),
        "w/o Risk": lambda: CurationConfig(lambda_risk=0.0, tau_risk=1.01),
        "w/o Weight": lambda: CurationConfig(weights={k: 0.25 for k in pos}),
        "w/o Feedback": lambda: CurationConfig(),
        "Full Model": lambda: CurationConfig(),
    }


def run_ablation(
    seeds: Sequence[int] = DEFAULT_SEEDS, n: int = DEFAULT_N, metric: str = "macro_f1",
) -> Dict[str, object]:
    """Reproduce Figure 4: remove one module at a time (mean ± std over seeds)."""
    variants = _variant_configs()
    per_seed: Dict[str, Dict[str, List[float]]] = {
        name: {metric: []} for name in ABLATION_ORDER
    }
    for seed in seeds:
        sp = split_corpus(generate_corpus(n=n, seed=seed))
        val, test = sp["validation"], sp["test"]
        for name in ABLATION_ORDER:
            cfg = variants[name]()
            pipe = CurationPipeline(config=cfg)
            if name != "w/o Feedback":     # every variant except this one uses feedback
                pipe.fit_feedback(val, rounds=FEEDBACK_ROUNDS)
            per_seed[name][metric].append(curation_metrics(pipe.curate(test), test)[metric])

    return {
        "config": {"seeds": list(seeds), "n": n, "metric": metric},
        "ablation": _aggregate(per_seed),
        "ablation_order": ABLATION_ORDER,
    }
