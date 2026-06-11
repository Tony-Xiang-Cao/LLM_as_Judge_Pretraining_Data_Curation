#!/usr/bin/env python3
"""Render all paper/README figures as dependency-free SVG.

Data figures are read from results/*.json (run the experiment scripts first).
The framework and mechanism diagrams are hand-drawn SVG.
"""

from __future__ import annotations

import html
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from judgecurate.svgplot import grouped_bar_chart, save_svg  # noqa: E402

FIG_DIR = os.path.join(ROOT, "paper", "figures")


def _load(name: str):
    path = os.path.join(ROOT, "results", name)
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}; run the experiment scripts first")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def fig_method_comparison() -> None:
    res = _load("method_comparison.json")
    methods = res["method_order"]
    short = {
        "Rule-based": "Rule",
        "Embedding-based": "Embed.",
        "Classifier-based": "Classif.",
        "Classifier-based (full features)": "Classif. (full)",
        "Distilled-judge": "Distilled",
        "LLM-as-Judge w/o Feedback": "Judge (no FB)",
        "Proposed (Judge+Feedback)": "Proposed",
        "Proposed (full-vocabulary judge)": "Upper bound",
    }
    cats = [short.get(m, m) for m in methods]
    series = {
        "Macro-F1": [res["methods"][m]["macro_f1"]["mean"] for m in methods],
        "Human Agreement": [res["methods"][m]["human_agreement"]["mean"] for m in methods],
    }
    svg = grouped_bar_chart(cats, series, title="Curation quality by method",
                            ylabel="score", ymax=1.0, width=960)
    save_svg(svg, os.path.join(FIG_DIR, "method_comparison.svg"))
    print("wrote method_comparison.svg")


def fig_ablation() -> None:
    res = _load("ablation.json")
    order = res["ablation_order"]
    cats = [n.replace("w/o ", "−") for n in order]
    series = {"Macro-F1": [res["ablation"][n]["macro_f1"]["mean"] for n in order]}
    svg = grouped_bar_chart(cats, series, title="Ablation: macro-F1 by module removed",
                            ylabel="Macro-F1", ymax=1.0)
    save_svg(svg, os.path.join(FIG_DIR, "ablation.svg"))
    print("wrote ablation.svg")


def _box(x, y, w, h, label, fill="#eff6ff", stroke="#2563eb"):
    lines = label.split("\n")
    t = "".join(
        f'<text x="{x+w/2:.0f}" y="{y+h/2 - (len(lines)-1)*7 + i*14:.0f}" '
        f'text-anchor="middle" font-size="12" fill="#111827">{html.escape(ln)}</text>'
        for i, ln in enumerate(lines)
    )
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="1.5"/>{t}')


def _arrow(x1, y1, x2, y2, color="#6b7280"):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="1.5" marker-end="url(#arrow)"/>')


_DEFS = ('<defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="7" refY="3" '
         'orient="auto" markerUnits="strokeWidth"><path d="M0,0 L7,3 L0,6 Z" '
         'fill="#6b7280"/></marker></defs>')


def fig_framework() -> None:
    W, H = 900, 348
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}" font-family="system-ui,Segoe UI,Arial">{_DEFS}',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<text x="{W/2}" y="26" text-anchor="middle" font-size="16" font-weight="600">'
         f'LLM-as-Judge data-governance closed loop</text>']
    steps = ["Raw\ncorpus", "Segment &\npreprocess", "LLM-as-Judge\n(5 attributes)",
             "Consistency\ncalibration", "Fusion +\nrisk penalty", "Keep /\nReview / Filter"]
    x = 24
    ys = 70
    bw, bh, gap = 124, 64, 18
    centers = []
    for i, s in enumerate(steps):
        fill = "#eef2ff" if i < 2 else ("#ecfeff" if i < 5 else "#f0fdf4")
        p.append(_box(x, ys, bw, bh, s, fill=fill))
        centers.append((x + bw, ys + bh / 2, x, x + bw / 2))
        if i > 0:
            px = centers[i - 1][0]
            p.append(_arrow(px, ys + bh / 2, x, ys + bh / 2))
        x += bw + gap
    # outputs
    oy = 170
    p.append(_box(700, oy, 176, 50, "Curated dataset\n(retention weights)", fill="#f0fdf4", stroke="#16a34a"))
    p.append(_box(700, oy + 70, 176, 46, "Human feedback /\nvalidation", fill="#faf5ff", stroke="#8b5cf6"))
    last_cx = 24 + 5 * (bw + gap) + bw / 2
    p.append(_arrow(last_cx, ys + bh, 788, oy))
    p.append(_arrow(last_cx, ys + bh, 740, oy + 70))
    # feedback arrow back to the fusion / threshold step
    p.append('<path d="M788,236 C 520,312 654,312 654,138" fill="none" stroke="#8b5cf6" '
             'stroke-width="1.5" stroke-dasharray="5,4" marker-end="url(#arrow)"/>')
    p.append('<text x="300" y="300" font-size="12" fill="#8b5cf6" font-weight="600">'
             'Feedback &amp; threshold update</text>')
    # attribute caption
    p.append('<text x="24" y="334" font-size="11" fill="#6b7280">Attributes: knowledge density · '
             'domain relevance · factuality · semantic completeness · risk</text>')
    p.append("</svg>")
    save_svg("\n".join(p), os.path.join(FIG_DIR, "framework.svg"))
    print("wrote framework.svg")


def fig_mechanism() -> None:
    W, H = 760, 300
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}" font-family="system-ui,Segoe UI,Arial">{_DEFS}',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<text x="{W/2}" y="26" text-anchor="middle" font-size="16" font-weight="600">'
         f'LLM-as-Judge knowledge discrimination</text>']
    p.append(_box(40, 60, 180, 50, "Input text sample"))
    p.append(_box(290, 60, 180, 50, "Rubric prompt\n(0–5 anchors)"))
    p.append(_box(540, 60, 180, 50, "JSON schema\n(structured output)"))
    p.append(_box(290, 150, 180, 52, "LLM-as-Judge\n(T rounds)", fill="#ecfeff"))
    for cx in (130, 380, 630):
        p.append(_arrow(cx, 110, 380, 150))
    p.append(_box(230, 232, 300, 50,
                  "{ knowledge_density, domain_relevance, factuality,\n"
                  "  semantic_completeness, risk }  +  consistency",
                  fill="#f0fdf4", stroke="#16a34a"))
    p.append(_arrow(380, 202, 380, 232))
    p.append("</svg>")
    save_svg("\n".join(p), os.path.join(FIG_DIR, "mechanism.svg"))
    print("wrote mechanism.svg")


def main() -> int:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig_framework()
    fig_mechanism()
    fig_method_comparison()
    fig_ablation()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
