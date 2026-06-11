#!/usr/bin/env python3
"""Reproduce the method-comparison table (paper Table 3) and save results.

Usage:
    python scripts/run_experiments.py            # default: 5 seeds, N=3000
    python scripts/run_experiments.py --seeds 7 --n 1200   # single quick run
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from judgecurate.experiments import DEFAULT_SEEDS, run_method_comparison  # noqa: E402

COLUMNS = [
    ("data_retention_rate", "Retain %", True),
    ("low_quality_filtering_rate", "Filter %", True),
    ("high_value_retention_rate", "HighVal %", True),
    ("human_agreement", "Agreement", False),
    ("macro_f1", "Macro-F1", False),
]


def render_table(result: dict) -> str:
    methods = result["methods"]
    header = "| Method | " + " | ".join(c[1] for c in COLUMNS) + " |"
    sep = "|" + "---|" * (len(COLUMNS) + 1)
    lines = [header, sep]
    for name in result["method_order"]:
        cells = []
        for key, _, is_pct in COLUMNS:
            m = methods[name][key]["mean"]
            cells.append(f"{m*100:.1f}" if is_pct else f"{m:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "method_comparison.json"))
    args = ap.parse_args()

    result = run_method_comparison(seeds=args.seeds, n=args.n)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print(f"# Method comparison (mean over {len(args.seeds)} seeds, N={args.n})\n")
    print(render_table(result))
    print(f"\nSaved -> {os.path.relpath(args.out, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
