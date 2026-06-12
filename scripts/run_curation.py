#!/usr/bin/env python3
"""Curate a JSONL corpus end-to-end and write decisions.

Each input line must be a JSON object with at least a `text` field (and
optionally `id`). Output rows add the governance decision and scores.

Examples:
    # offline heuristic judge (default, no API key)
    python scripts/run_curation.py --in data/mini_corpus.jsonl --out curated.jsonl

    # real Claude judge (needs ANTHROPIC_API_KEY and `pip install judgecurate[judge]`)
    python scripts/run_curation.py --in corpus.jsonl --out curated.jsonl --judge anthropic
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from judgecurate.decision import decide_calibrated  # noqa: E402
from judgecurate.judges import get_judge  # noqa: E402
from judgecurate.judges.cached import CachedJudge  # noqa: E402
from judgecurate.pipeline import CurationPipeline  # noqa: E402
from judgecurate.schema import Sample  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--judge", default="heuristic",
                    choices=["heuristic", "anthropic", "openai", "vllm", "ollama"])
    ap.add_argument("--model", default=None, help="model id for API judges")
    ap.add_argument("--base-url", default=None,
                    help="OpenAI-compatible endpoint (e.g. a local vLLM/Ollama server)")
    ap.add_argument("--cache", default=None, help="optional JSONL judge cache path")
    ap.add_argument("--keep-only", action="store_true", help="only write retained samples")
    args = ap.parse_args()

    judge_kwargs = {}
    if args.model:
        judge_kwargs["model"] = args.model
    if args.base_url:
        judge_kwargs["base_url"] = args.base_url
    judge = get_judge(args.judge, **judge_kwargs)
    if args.cache:
        judge = CachedJudge(judge, args.cache)
    pipe = CurationPipeline(judge=judge)

    samples = []
    with open(args.inp, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            samples.append(Sample(id=str(rec.get("id", i)), text=rec["text"],
                                  source=rec.get("source", "unknown")))

    counts = Counter()
    n_written = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for s in samples:
            calibrated = pipe.judge.judge(s.text, pipe.config.n_rounds)
            dec = decide_calibrated(calibrated, pipe.config)
            counts[dec.label_name] += 1
            if args.keep_only and dec.label_name != "retain":
                continue
            out.write(json.dumps({
                "id": s.id,
                "text": s.text,
                "decision": dec.label_name,
                "score": round(dec.score, 4),
                "retention_weight": round(dec.retention_weight, 4),
                "scores": calibrated.scores.to_dict(),
                "consistency": round(calibrated.consistency, 4),
            }, ensure_ascii=False) + "\n")
            n_written += 1

    print(f"curated {len(samples)} samples with judge={args.judge}: {dict(counts)}")
    print(f"wrote {n_written} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
