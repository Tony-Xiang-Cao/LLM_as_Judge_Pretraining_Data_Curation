"""Minimal command-line interface: ``python -m judgecurate ...``.

Subcommands:
  score "<text>"     judge + curate a single string, print the decision as JSON
  demo               generate a few sample documents and curate them
"""

from __future__ import annotations

import argparse
import json
import sys

from .datagen import generate_corpus
from .pipeline import CurationPipeline


def _cmd_score(args: argparse.Namespace) -> int:
    pipe = CurationPipeline()
    dec = pipe.curate_text(args.text)
    calibrated = pipe.judge.judge(args.text, pipe.config.n_rounds)
    print(json.dumps({
        "label": dec.label_name,
        "score": round(dec.score, 3),
        "fusion": round(dec.fusion, 3),
        "retention_weight": round(dec.retention_weight, 3),
        "risk_norm": round(dec.risk_norm, 3),
        "consistency": round(dec.consistency, 3),
        "scores": calibrated.scores.to_dict(),
        "reason": dec.reason,
    }, indent=2))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    pipe = CurationPipeline()
    samples = generate_corpus(n=args.n, seed=args.seed)
    decisions = pipe.curate(samples)
    for s, d in zip(samples, decisions):
        print(f"[{d.label_name:6s}] S={d.score:+.2f} risk={d.risk_norm:.2f} "
              f"src={s.source:12s} gold={s.gold_label} :: {s.text[:70]}…")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="judgecurate", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_score = sub.add_parser("score", help="curate a single text")
    p_score.add_argument("text")
    p_score.set_defaults(func=_cmd_score)

    p_demo = sub.add_parser("demo", help="curate a few sample documents")
    p_demo.add_argument("-n", type=int, default=12)
    p_demo.add_argument("--seed", type=int, default=7)
    p_demo.set_defaults(func=_cmd_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
