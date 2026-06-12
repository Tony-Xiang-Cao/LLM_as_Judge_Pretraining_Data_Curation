#!/usr/bin/env python3
"""Export pgfplots-ready data tables for the LaTeX paper figures.

Runs the standard pipeline (seed 7, the shipped benchmark configuration) and
writes small whitespace-delimited ``.dat`` tables under ``paper/figures/``:

* ``scatter_{retain,review,filter}.dat`` — comprehensive score S_i vs
  normalised risk for the test split, grouped by the pipeline's decision
  (Figure: decision space).
* ``feedback_curve.dat`` — validation error and thresholds per feedback round
  (Figure: closed-loop convergence).
* ``figdata.json`` (in results/) — the same data plus adopted thresholds, for
  provenance.

Deterministic; safe to re-run.
"""

from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from judgecurate.datagen import generate_corpus, split_corpus  # noqa: E402
from judgecurate.pipeline import CurationPipeline  # noqa: E402
from judgecurate.schema import FILTER, RETAIN, REVIEW  # noqa: E402

FIG_DIR = os.path.join(ROOT, "paper", "figures")
SEED = 7
N = 3000
FEEDBACK_ROUNDS = 16
MAX_POINTS_PER_CLASS = 260


def main() -> int:
    os.makedirs(FIG_DIR, exist_ok=True)
    sp = split_corpus(generate_corpus(n=N, seed=SEED))
    val, test = sp["validation"], sp["test"]

    pipe = CurationPipeline()
    fb = pipe.fit_feedback(val, rounds=FEEDBACK_ROUNDS)
    decisions = pipe.curate(test)

    # ---- decision-space scatter ------------------------------------------ #
    groups = {RETAIN: [], REVIEW: [], FILTER: []}
    for d in decisions:
        groups[d.label].append((d.score, d.risk_norm))
    rng = random.Random(SEED)
    names = {RETAIN: "retain", REVIEW: "review", FILTER: "filter"}
    for label, pts in groups.items():
        if len(pts) > MAX_POINTS_PER_CLASS:
            pts = rng.sample(pts, MAX_POINTS_PER_CLASS)
        path = os.path.join(FIG_DIR, f"scatter_{names[label]}.dat")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("score risk\n")
            for s, r in pts:
                fh.write(f"{s:.4f} {r:.4f}\n")
        print(f"wrote {path} ({len(pts)} pts)")

    # ---- feedback convergence -------------------------------------------- #
    path = os.path.join(FIG_DIR, "feedback_curve.dat")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("round error overretain overfilter taulow tauhigh\n")
        for h in fb.history:
            fh.write(f"{h['round']} {h['error']:.4f} {h['over_retain']:.4f} "
                     f"{h['over_filter']:.4f} {h['tau_low']:.4f} {h['tau_high']:.4f}\n")
    print(f"wrote {path} ({len(fb.history)} rounds)")

    # ---- provenance ------------------------------------------------------- #
    out = {
        "seed": SEED,
        "n": N,
        "feedback": {
            "strategy": fb.strategy,
            "initial_error": fb.initial_error,
            "final_error": fb.final_error,
            "history": fb.history,
        },
        "config": {
            "tau_low": pipe.config.tau_low,
            "tau_high": pipe.config.tau_high,
            "tau_risk": pipe.config.tau_risk,
            "lambda_risk": pipe.config.lambda_risk,
        },
        "decision_counts": {names[k]: len(v) for k, v in groups.items()},
    }
    with open(os.path.join(ROOT, "results", "figdata.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("wrote results/figdata.json")
    print(json.dumps(out["config"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
