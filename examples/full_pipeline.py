#!/usr/bin/env python3
"""A modern curation pipeline end-to-end (offline, no API key, no GPU):

    dedup  ->  decontaminate  ->  judge + feedback  ->  diversity-aware select

Run from the repo root:
    python examples/full_pipeline.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from judgecurate import (  # noqa: E402
    CurationPipeline,
    Decontaminator,
    MinHashDeduplicator,
    diversity_metrics,
    diversity_select,
)
from judgecurate.datagen import generate_corpus, split_corpus  # noqa: E402
from judgecurate.schema import RETAIN, Sample  # noqa: E402

# A raw corpus with some injected duplicates (as real crawls always have).
corpus = generate_corpus(n=1000, seed=7)
corpus += [Sample(id=f"dup-{i}", text=corpus[i].text, source="web")
           for i in range(40)]
print(f"raw corpus: {len(corpus)} docs")

# 1) Near-duplicate removal (MinHash + LSH).
kept, dropped = MinHashDeduplicator(threshold=0.8).deduplicate(corpus)
print(f"1. dedup:        kept {len(kept)}, dropped {len(dropped)} near-duplicates")

# 2) Benchmark decontamination (n-gram overlap with held-out eval text).
benchmark = ["the held out benchmark question about photosynthesis and enzymes "
             "that must never leak into training data"]
clean, contaminated = Decontaminator(benchmark, n=5).split(kept)
print(f"2. decontam:     kept {len(clean)}, flagged {len(contaminated)}")

# 3) Judge + feedback-calibrated three-way decision.
splits = split_corpus(generate_corpus(n=1000, seed=7))
pipe = CurationPipeline()
pipe.fit_feedback(splits["validation"], rounds=16)
decisions = pipe.curate(clean)
retained = [(s, d) for s, d in zip(clean, decisions) if d.label == RETAIN]
print(f"3. judge:        retained {len(retained)} / {len(clean)} "
      f"(thresholds tuned to tau_low={pipe.config.tau_low:.2f}, "
      f"tau_high={pipe.config.tau_high:.2f})")

# 4) Diversity-aware final selection under a token budget (QuRating's
#    quality<->diversity temperature: 0 = pure top-k, 1 = max coverage).
budget = min(200, len(retained))
samples = [s for s, _ in retained]
scores = [d.score for _, d in retained]
for temp in (0.0, 0.5):
    idx = diversity_select(samples, scores, budget=budget, temperature=temp)
    sel = [samples[i] for i in idx]
    q = sum(scores[i] for i in idx) / len(idx)
    div = diversity_metrics(sel)["mean_pairwise_distance"]
    print(f"4. select t={temp}: quality={q:.3f}  diversity={div:.3f}  "
          f"({len(sel)} docs)")

print("\nDone — the final selection trades a little mean quality for coverage.")
