"""Tiny dependency-free SVG bar charts for the paper figures.

Just enough to render grouped bar charts (and single-series bars) as clean SVG
that GitHub renders inline — so ``scripts/make_figures.py`` needs no matplotlib
and runs anywhere, keeping with the project's zero-dependency stance.
"""

from __future__ import annotations

import html
from typing import Dict, List, Sequence

_PALETTE = ["#2563eb", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#0ea5e9"]


def _esc(s: str) -> str:
    return html.escape(str(s))


def grouped_bar_chart(
    categories: Sequence[str],
    series: Dict[str, Sequence[float]],
    title: str = "",
    ylabel: str = "",
    width: int = 720,
    height: int = 420,
    ymax: float = 1.0,
    value_fmt: str = "{:.3f}",
) -> str:
    """Render a grouped bar chart to an SVG string."""
    margin_l, margin_r, margin_t, margin_b = 64, 24, 56, 72
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b
    n_cat = len(categories)
    n_ser = len(series)
    group_w = plot_w / n_cat
    bar_w = group_w * 0.8 / max(1, n_ser)

    parts: List[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui,Segoe UI,Arial">'
    )
    parts.append(f'<rect width="{width}" height="{height}" fill="white"/>')
    if title:
        parts.append(
            f'<text x="{width/2}" y="28" text-anchor="middle" '
            f'font-size="17" font-weight="600">{_esc(title)}</text>'
        )

    # y gridlines + labels
    n_ticks = 5
    for i in range(n_ticks + 1):
        frac = i / n_ticks
        y = margin_t + plot_h * (1 - frac)
        val = ymax * frac
        parts.append(
            f'<line x1="{margin_l}" y1="{y:.1f}" x2="{margin_l+plot_w}" y2="{y:.1f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{margin_l-8}" y="{y+4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#6b7280">{val:.1f}</text>'
        )
    if ylabel:
        parts.append(
            f'<text x="16" y="{margin_t+plot_h/2}" text-anchor="middle" font-size="12" '
            f'fill="#374151" transform="rotate(-90 16 {margin_t+plot_h/2})">{_esc(ylabel)}</text>'
        )

    # bars
    ser_names = list(series.keys())
    for ci, cat in enumerate(categories):
        gx = margin_l + ci * group_w
        for si, name in enumerate(ser_names):
            val = series[name][ci]
            h = plot_h * (max(0.0, min(ymax, val)) / ymax)
            x = gx + group_w * 0.1 + si * bar_w
            y = margin_t + plot_h - h
            color = _PALETTE[si % len(_PALETTE)]
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w*0.92:.1f}" height="{h:.1f}" '
                f'fill="{color}" rx="2"/>'
            )
            parts.append(
                f'<text x="{x+bar_w*0.46:.1f}" y="{y-4:.1f}" text-anchor="middle" '
                f'font-size="10" fill="#374151">{value_fmt.format(val)}</text>'
            )
        # category label
        parts.append(
            f'<text x="{gx+group_w/2:.1f}" y="{margin_t+plot_h+18:.1f}" text-anchor="middle" '
            f'font-size="11" fill="#111827">{_esc(cat)}</text>'
        )

    # axis line
    parts.append(
        f'<line x1="{margin_l}" y1="{margin_t+plot_h}" x2="{margin_l+plot_w}" '
        f'y2="{margin_t+plot_h}" stroke="#9ca3af" stroke-width="1.5"/>'
    )

    # legend
    if n_ser > 1:
        lx = margin_l
        ly = height - 22
        for si, name in enumerate(ser_names):
            color = _PALETTE[si % len(_PALETTE)]
            parts.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="12" fill="{color}" rx="2"/>')
            parts.append(f'<text x="{lx+17}" y="{ly}" font-size="12" fill="#374151">{_esc(name)}</text>')
            lx += 30 + 8 * len(name)
    parts.append("</svg>")
    return "\n".join(parts)


def save_svg(svg: str, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(svg)
