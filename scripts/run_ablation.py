#!/usr/bin/env python3
"""Reproduce the ablation (paper Figure 4) and save results.

Removes one module at a time (consistency calibration, risk control, attribute
weighting, feedback) and reports the macro-F1 drop.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from judgecurate.experiments import DEFAULT_SEEDS, run_ablation  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "ablation.json"))
    args = ap.parse_args()

    result = run_ablation(seeds=args.seeds, n=args.n)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    full = result["ablation"]["Full Model"]["macro_f1"]["mean"]
    print(f"# Ablation (mean macro-F1 over {len(args.seeds)} seeds, N={args.n})\n")
    print("| Setting | Macro-F1 | Δ vs Full |")
    print("|---|---|---|")
    for name in result["ablation_order"]:
        m = result["ablation"][name]["macro_f1"]["mean"]
        delta = "" if name == "Full Model" else f"{m - full:+.3f}"
        print(f"| {name} | {m:.3f} | {delta} |")
    print(f"\nSaved -> {os.path.relpath(args.out, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
