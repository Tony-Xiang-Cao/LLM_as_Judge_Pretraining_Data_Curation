#!/usr/bin/env python3
"""A 60-second tour of judgecurate (offline, no API key, no GPU).

Run from the repo root:
    python examples/quickstart.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from judgecurate import CurationPipeline, curation_metrics  # noqa: E402
from judgecurate.datagen import generate_corpus, split_corpus  # noqa: E402
from judgecurate.judges import HeuristicJudge  # noqa: E402

print("1) Score a few documents with the offline judge\n")
judge = HeuristicJudge(noise=0.0)
docs = [
    "The mitochondrion produces ATP. According to the 1961 study, the proton "
    "gradient drives synthesis at roughly 30 units per cycle.",
    "buy now!! click here for free money, your password is needed, act now!!!",
    "It was a nice day and people walked around [truncated] ...continued read more",
]
for d in docs:
    s = judge.judge(d, n_rounds=3).scores
    print(f"  kd={s.knowledge_density:.1f} dr={s.domain_relevance:.1f} "
          f"fact={s.factuality:.1f} comp={s.semantic_completeness:.1f} "
          f"risk={s.risk:.1f}  ::  {d[:55]}…")

print("\n2) Curate them end-to-end\n")
pipe = CurationPipeline()
for d in docs:
    dec = pipe.curate_text(d)
    print(f"  [{dec.label_name:6s}] S={dec.score:+.2f}  u={dec.retention_weight:.2f}")

print("\n3) Evaluate the pipeline on the controlled benchmark (with feedback)\n")
splits = split_corpus(generate_corpus(n=1200, seed=7))
gov, val, test = splits["governance"], splits["validation"], splits["test"]

def _summary(decisions):
    m = curation_metrics(decisions, test)
    return {k: round(m[k], 3)
            for k in ("human_agreement", "macro_f1", "low_quality_filtering_rate")}


base = CurationPipeline()
print("   without feedback:", _summary(base.curate(test)))

tuned = CurationPipeline()
tuned.fit_feedback(val, rounds=16)
print("   with feedback:   ", _summary(tuned.curate(test)))
print(f"\n   feedback tuned thresholds -> tau_low={tuned.config.tau_low:.3f} "
      f"tau_high={tuned.config.tau_high:.3f}")
print("\nDone. See README.md and paper/paper.md for the full story.")
