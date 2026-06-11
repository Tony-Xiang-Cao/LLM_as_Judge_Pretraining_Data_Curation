#!/usr/bin/env python3
"""Render paper/paper.md to an editable Word document (paper/paper.docx).

Handles the subset of Markdown the paper actually uses: headings, paragraphs,
bold/italic/inline-code, bullet and numbered lists, fenced code blocks,
GitHub-flavoured tables, block quotes, horizontal rules, and figure images.

Figures are SVG; on macOS we convert them to PNG with the built-in `qlmanage`
and trim the surrounding whitespace before embedding. If conversion is not
available, the figure is replaced by its caption plus a pointer to the file.

Dependencies (not part of the core engine): python-docx, Pillow.
    pip install python-docx Pillow
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_MD = os.path.join(ROOT, "paper", "paper.md")
PAPER_DOCX = os.path.join(ROOT, "paper", "paper.docx")
FIG_DIR = os.path.join(ROOT, "paper", "figures")

CODE_FONT = "Consolas"
CODE_SHADE = "F2F2F2"


# --------------------------------------------------------------------------- #
# Figure conversion (SVG -> trimmed PNG) via macOS qlmanage
# --------------------------------------------------------------------------- #

def svg_to_png(svg_path: str, out_dir: str) -> str | None:
    if not shutil.which("qlmanage"):
        return None
    subprocess.run(["qlmanage", "-t", "-s", "2000", "-o", out_dir, svg_path],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    raw = os.path.join(out_dir, os.path.basename(svg_path) + ".png")
    if not os.path.exists(raw):
        return None
    try:
        from PIL import Image
    except ImportError:
        return raw
    img = Image.open(raw).convert("RGBA")
    # Composite onto white, then trim the uniform border.
    from PIL import Image as _I
    bg = _I.new("RGB", img.size, (255, 255, 255))
    bg.paste(img, mask=img.split()[3])
    from PIL import ImageChops
    diff = ImageChops.difference(bg, _I.new("RGB", bg.size, (255, 255, 255)))
    box = diff.getbbox()
    if box:
        pad = 12
        box = (max(0, box[0] - pad), max(0, box[1] - pad),
               min(bg.width, box[2] + pad), min(bg.height, box[3] + pad))
        bg = bg.crop(box)
    trimmed = os.path.join(out_dir, os.path.basename(svg_path) + ".trim.png")
    bg.save(trimmed)
    return trimmed


# --------------------------------------------------------------------------- #
# Inline formatting: **bold**, *italic*, `code`, [text](url)
# --------------------------------------------------------------------------- #

_INLINE = re.compile(
    r"(\*\*.+?\*\*|`[^`]+`|\*[^*]+?\*|\[[^\]]+\]\([^)]+\))"
)


def add_runs(paragraph, text: str) -> None:
    text = text.replace("—", "—").replace("–", "–")
    for tok in _INLINE.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            paragraph.add_run(tok[2:-2]).bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = paragraph.add_run(tok[1:-1])
            r.font.name = CODE_FONT
            r.font.size = Pt(9.5)
        elif tok.startswith("*") and tok.endswith("*"):
            paragraph.add_run(tok[1:-1]).italic = True
        elif tok.startswith("["):
            m = re.match(r"\[([^\]]+)\]\(([^)]+)\)", tok)
            if m:
                paragraph.add_run(m.group(1))  # render link text only
            else:
                paragraph.add_run(tok)
        else:
            paragraph.add_run(tok)


def shade(cell_or_para_element, fill: str) -> None:
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    pr = cell_or_para_element.get_or_add_tcPr() if hasattr(cell_or_para_element, "get_or_add_tcPr") \
        else cell_or_para_element.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    pr.append(shd)


# --------------------------------------------------------------------------- #
# Block-level rendering
# --------------------------------------------------------------------------- #

def render(md: str, doc: Document, tmp: str) -> None:
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]

        # fenced code block
        if line.strip().startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            shade(p._p, CODE_SHADE)
            run = p.add_run("\n".join(buf))
            run.font.name = CODE_FONT
            run.font.size = Pt(9)
            continue

        # table
        if line.lstrip().startswith("|") and i + 1 < len(lines) and re.match(
                r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append(lines[i])
                i += 1
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
            cells = [cells[0]] + cells[2:]  # drop the |---| separator
            ncol = len(cells[0])
            table = doc.add_table(rows=0, cols=ncol)
            table.style = "Light Grid Accent 1"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for r_idx, row in enumerate(cells):
                tr = table.add_row().cells
                for c_idx in range(ncol):
                    val = row[c_idx] if c_idx < len(row) else ""
                    cp = tr[c_idx].paragraphs[0]
                    cp.paragraph_format.space_after = Pt(2)
                    cp.paragraph_format.space_before = Pt(2)
                    add_runs(cp, val)
                    if r_idx == 0:
                        for run in cp.runs:
                            run.bold = True
            doc.add_paragraph()
            continue

        # image  ![alt](path)
        m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line.strip())
        if m:
            rel = m.group(2)
            svg = os.path.normpath(os.path.join(os.path.dirname(PAPER_MD), rel))
            png = svg_to_png(svg, tmp) if svg.endswith(".svg") else (svg if os.path.exists(svg) else None)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if png and os.path.exists(png):
                p.add_run().add_picture(png, width=Inches(5.6))
            else:
                r = p.add_run(f"[figure: {rel}]")
                r.italic = True
            i += 1
            continue

        # headings
        if line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=3)
            i += 1
            continue
        if line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=2)
            i += 1
            continue
        if line.startswith("# "):
            h = doc.add_heading(line[2:].strip(), level=0)
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1
            continue

        # horizontal rule -> page-ish separator (just spacing)
        if line.strip() == "---":
            doc.add_paragraph()
            i += 1
            continue

        # block quote (may span several lines)
        if line.lstrip().startswith(">"):
            buf = []
            while i < len(lines) and lines[i].lstrip().startswith(">"):
                buf.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.3)
            shade(p._p, "FBF3D6")
            add_runs(p, " ".join(x for x in buf if x.strip()))
            continue

        # bullet list
        if re.match(r"^\s*[-*]\s+", line):
            p = doc.add_paragraph(style="List Bullet")
            add_runs(p, re.sub(r"^\s*[-*]\s+", "", line))
            i += 1
            continue

        # numbered list
        if re.match(r"^\s*\d+\.\s+", line):
            p = doc.add_paragraph(style="List Number")
            add_runs(p, re.sub(r"^\s*\d+\.\s+", "", line))
            i += 1
            continue

        # blank
        if not line.strip():
            i += 1
            continue

        # plain paragraph: gather until blank / block start
        buf = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(
                r"^(\s*[-*]\s+|\s*\d+\.\s+|#{1,3}\s|>|\||```|!\[)", lines[i]) \
                and lines[i].strip() != "---":
            buf.append(lines[i])
            i += 1
        add_runs(doc.add_paragraph(), " ".join(b.strip() for b in buf))


def main() -> None:
    with open(PAPER_MD, encoding="utf-8") as fh:
        md = fh.read()

    doc = Document()
    # Base body font + margins.
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    for section in doc.sections:
        section.top_margin = section.bottom_margin = Inches(0.9)
        section.left_margin = section.right_margin = Inches(1.0)
    # Mute heading colour to near-black for a paper look.
    for lvl in ("Heading 1", "Heading 2", "Heading 3", "Title"):
        try:
            doc.styles[lvl].font.color.rgb = RGBColor(0x11, 0x11, 0x11)
        except KeyError:
            pass

    with tempfile.TemporaryDirectory() as tmp:
        render(md, doc, tmp)
        doc.save(PAPER_DOCX)
    print(f"wrote {PAPER_DOCX}")


if __name__ == "__main__":
    main()
